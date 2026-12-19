"""Unit tests for V3PerceptiveConvActor, fixed command scaling, ONNX opset-17 parity, and CPU ORT latency."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import pytest
from tensordict import TensorDict
import torch

from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.v3.abi import (
    V3_COMMAND_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_FRAME_DIM,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PROPRIO_DIM,
    V3UnifiedTargets,
    export_v3_onnx,
    make_v3_command,
    make_v3_observation,
    mirror_v3_actions,
    mirror_v3_actor_obs,
)
from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
    V3PPOConfig,
    V3PerceptiveConvActor,
    build_v3_ppo,
    run_v3_ppo_loop,
)


def _dummy_obs(batch: int = 8, priv_dim: int = 16, *, extero_valid: float = 1.0, seed: int = 7) -> TensorDict:
    g = torch.Generator().manual_seed(seed)
    hist = torch.randn(batch, V3_HISTORY, V3_FRAME_DIM, generator=g) * 0.2
    cmd = torch.from_numpy(make_v3_command(vx=0.45, target_com_height=0.326, mode="locomotion")).unsqueeze(0).repeat(batch, 1)
    scan = torch.randn(batch, V3_HEIGHT_SCAN_DIM, generator=g).clamp(-1.0, 0.6) * 0.15
    actor_obs = make_v3_observation(hist, cmd, extero_valid=extero_valid, height_scan=scan)
    priv_obs = torch.randn(batch, priv_dim, generator=g) * 0.1
    return TensorDict({"actor": actor_obs, "privileged": priv_obs}, batch_size=[batch])


def test_v3_perceptive_conv_actor_zero_init_blind_equivalence_and_gradient_isolation() -> None:
    torch.manual_seed(11)
    obs = _dummy_obs(batch=6, extero_valid=1.0, seed=11)
    groups = {"actor": ["actor"], "critic": ["actor", "privileged"]}
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": 0.15, "std_type": "log"}
    actor = V3PerceptiveConvActor(
        obs,
        groups,
        "actor",
        V3_N_JOINTS,
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        distribution_cfg=dist_cfg,
    )

    # Normalizer MUST only normalize 256-D proprio, never commands or height scan.
    assert tuple(actor.obs_normalizer._mean.shape) == (1, V3_PROPRIO_DIM)

    # Update normalizer on mixed proprio + constant commands + void scans.
    for step in range(25):
        batch = _dummy_obs(batch=16, extero_valid=1.0, seed=100 + step)
        batch["actor"][:, V3_HEIGHT_SCAN_SLICE] = -1.0
        actor.update_normalization(batch)

    # Update 0 (zero-init extero_proj): perceptive with harsh voids == blind bit-for-bit.
    obs_perc = obs.clone()
    obs_perc["actor"][:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_perc["actor"][:, V3_HEIGHT_SCAN_SLICE] = -1.0
    obs_perc["actor"][0, V3_HEIGHT_SCAN_SLICE] = 0.55

    obs_blind = obs_perc.clone()
    obs_blind["actor"][:, V3_EXTERO_VALID_SLICE] = 0.0
    obs_blind["actor"][:, V3_HEIGHT_SCAN_SLICE] = 0.0

    with torch.no_grad():
        y_perc_0 = actor(obs_perc)
        y_blind_0 = actor(obs_blind)
    assert float((y_perc_0 - y_blind_0).abs().max().item()) == 0.0

    # After extero_proj becomes non-zero, blind samples MUST remain invariant to scan & yield zero conv/proj grads.
    with torch.no_grad():
        actor.extero_proj.weight.normal_(0.0, 0.05)
        actor.extero_proj.bias.normal_(0.0, 0.02)

    obs_blind_noisy = obs_blind.clone()
    obs_blind_noisy["actor"][:, V3_HEIGHT_SCAN_SLICE] = -1.0
    obs_blind_noisy["actor"][1, V3_HEIGHT_SCAN_SLICE] = 0.60

    actor.zero_grad(set_to_none=True)
    y_blind_a = actor(obs_blind)
    y_blind_b = actor(obs_blind_noisy)
    assert float((y_blind_a - y_blind_b).abs().max().item()) == 0.0
    y_blind_a.pow(2).sum().backward()
    for p in list(actor.conv_encoder.parameters()) + list(actor.extero_proj.parameters()):
        if p.grad is not None:
            assert float(p.grad.abs().max().item()) == 0.0

    # Meanwhile, perceptive samples DO respond to heightmap & pass finite gradients to conv_encoder + extero_proj.
    actor.zero_grad(set_to_none=True)
    y_perc_1 = actor(obs_perc)
    assert float((y_perc_1 - y_blind_a.detach()).abs().max().item()) > 1e-4
    y_perc_1.pow(2).sum().backward()
    assert actor.extero_proj.weight.grad is not None
    assert float(actor.extero_proj.weight.grad.abs().max().item()) > 1e-6
    conv_grad_max = max(float(p.grad.abs().max().item()) for p in actor.conv_encoder.parameters() if p.grad is not None)
    assert conv_grad_max > 1e-6


def test_v3_perceptive_conv_actor_fixed_cmd_scaling_no_saturation() -> None:
    torch.manual_seed(19)
    obs0 = _dummy_obs(batch=8, extero_valid=1.0, seed=19)
    actor = V3PerceptiveConvActor(
        obs0,
        {"actor": ["actor"]},
        "actor",
        V3_N_JOINTS,
        hidden_dims=(512, 384, 256),
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.10, "std_type": "log"},
    )
    # Feed 120 batches with strictly constant command (e.g. run forward only, h=0.326, upper=0).
    for k in range(120):
        b = _dummy_obs(batch=32, extero_valid=1.0, seed=200 + k)
        actor.update_normalization(b)

    # Probe OOD commands that blew up running normalizers (9sigma / 62sigma / 118sigma).
    base = obs0["actor"][:1].clone()
    cmds = [
        make_v3_command(vx=-0.40, target_com_height=0.326, mode="locomotion"),  # S reverse
        make_v3_command(vx=0.0, vy=0.30, target_com_height=0.326, mode="locomotion"),  # Q/E strafe
        make_v3_command(vx=0.0, vyaw=0.80, target_com_height=0.326, mode="locomotion"),  # A/D turn
        make_v3_command(vx=0.30, target_com_height=0.20, mode="locomotion"),  # C crouch
        make_v3_command(
            vx=0.35,
            target_com_height=0.22,
            upper_6dof=(0.30, 0.55, -0.25, -0.45, 0.20, -0.35),
            mode="locomotion",
        ),  # upper 6-DOF
    ]
    probe = base.repeat(len(cmds), 1)
    for i, c in enumerate(cmds):
        probe[i, V3_COMMAND_SLICE] = torch.from_numpy(c)

    scaled = (probe[:, V3_COMMAND_SLICE] - actor.cmd_center) * actor.cmd_inv_scale
    assert float(scaled.abs().max().item()) < 2.0

    with torch.no_grad():
        lat = actor.encode_tensor(probe)
        out = actor(TensorDict({"actor": probe}, batch_size=[len(cmds)]))
    assert torch.isfinite(lat).all() and torch.isfinite(out).all()
    assert float(lat.abs().max().item()) < 10.0


def test_v3_perceptive_conv_actor_onnx_opset17_parity_and_latency(tmp_path: Path) -> None:
    torch.manual_seed(23)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.25, knee_bend=0.30)
    obs = _dummy_obs(batch=12, extero_valid=1.0, seed=23)
    obs["actor"][:4, V3_EXTERO_VALID_SLICE] = 0.0
    obs["actor"][:4, V3_HEIGHT_SCAN_SLICE] = 0.0
    obs["actor"][4:8, V3_HEIGHT_SCAN_SLICE] = -1.0  # harsh void cells

    actor = V3PerceptiveConvActor(
        obs,
        {"actor": ["actor"]},
        "actor",
        V3_N_JOINTS,
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.10, "std_type": "log"},
    )
    for k in range(10):
        actor.update_normalization(_dummy_obs(batch=16, extero_valid=1.0, seed=300 + k))
    # Populate non-zero extero_proj & output head so ONNX parity exercises the full Conv2d + residual path.
    with torch.no_grad():
        actor.extero_proj.weight.normal_(0.0, 0.04)
        actor.extero_proj.bias.normal_(0.0, 0.01)

    onnx_path = tmp_path / "conv_actor.onnx"
    receipt_path = tmp_path / "conv_policy.json"
    receipt = export_v3_onnx(
        actor,
        action_map,
        onnx_path,
        obs["actor"],
        metadata={"arch": "perceptive_conv2d"},
        receipt_path=receipt_path,
        atol=1e-5,
    )
    assert receipt["ort_parity_max_abs_rad"]["overall"] < 1e-5
    assert receipt["metadata"]["arch"] == "perceptive_conv2d"

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # Verify ONNX blind invariance to scan values.
    b_zero = obs["actor"][:1].clone()
    b_zero[:, V3_EXTERO_VALID_SLICE] = 0.0
    b_zero[:, V3_HEIGHT_SCAN_SLICE] = 0.0
    b_void = b_zero.clone()
    b_void[:, V3_HEIGHT_SCAN_SLICE] = -1.0
    out_z = sess.run(["targets"], {"obs": b_zero.numpy()})[0]
    out_v = sess.run(["targets"], {"obs": b_void.numpy()})[0]
    assert float(np.max(np.abs(out_z - out_v))) == 0.0

    # Benchmark CPU ORT single-step latency (batch=1, 1 thread): MUST be < 1.5 ms.
    single = obs["actor"][8:9].numpy()
    for _ in range(25):
        sess.run(["targets"], {"obs": single})
    n_iters = 200
    t0 = perf_counter()
    for _ in range(n_iters):
        sess.run(["targets"], {"obs": single})
    mean_ms = (perf_counter() - t0) * 1000.0 / n_iters
    assert mean_ms < 1.5, f"CPU ORT single-step latency {mean_ms:.3f} ms exceeded 1.5 ms budget"


def test_v3_ppo_conv2d_loop_symmetry_resume_and_mlp_backward_compat(tmp_path: Path) -> None:
    torch.manual_seed(31)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.25, knee_bend=0.30)

    class _TinyTask:
        def __init__(self, n: int = 8) -> None:
            self.n = n
            self.step_idx = 0

        def observe(self) -> TensorDict:
            ev = torch.ones(self.n, 1)
            ev[: self.n // 2] = 0.0
            td = _dummy_obs(batch=self.n, priv_dim=12, extero_valid=1.0, seed=400 + self.step_idx)
            td["actor"][:, V3_EXTERO_VALID_SLICE] = ev
            td["actor"][: self.n // 2, V3_HEIGHT_SCAN_SLICE] = 0.0
            return td

        def step(self, actions: torch.Tensor):
            self.step_idx += 1
            obs = self.observe()
            rew = -0.1 * actions.pow(2).mean(dim=-1) + 0.25 * obs["actor"][:, V3_EXTERO_VALID_SLICE].squeeze(-1)
            done = torch.zeros(self.n, dtype=torch.bool)
            timeout = torch.zeros(self.n, dtype=torch.float32)
            return obs, obs, rew, done, timeout, {"primary_metric_mean": torch.full((self.n,), 0.5)}

        def snapshot(self) -> dict[str, int]:
            return {"step_idx": self.step_idx}

        def restore(self, snap: dict[str, int]) -> None:
            self.step_idx = int(snap["step_idx"])

    def _sym_fn(env=None, obs=None, actions=None):
        del env
        obs_out = None
        if obs is not None:
            m = obs.clone()
            m["actor"] = mirror_v3_actor_obs(obs["actor"], flip_gait_clock=True)
            obs_out = torch.cat((obs, m), dim=0)
        act_out = None
        if actions is not None:
            act_out = torch.cat((actions, mirror_v3_actions(actions)), dim=0)
        return obs_out, act_out

    task = _TinyTask(n=8)
    # 1. Backward compatibility: default arch == "mlp" uses MLPModel with 458-D normalizer.
    cfg_mlp = V3PPOConfig(total_updates=1, horizon=4, device="cpu", hidden_dims=(64, 32))
    assert cfg_mlp.arch == "mlp"
    ppo_mlp = build_v3_ppo(task, cfg_mlp, task.observe())
    assert tuple(ppo_mlp.actor.obs_normalizer._mean.shape) == (1, V3_OBS_DIM)

    # 2. perceptive_conv2d PPO training + symmetry + ONNX export + resume round-trip.
    out_dir = tmp_path / "conv_run"
    cfg_conv = V3PPOConfig(
        total_updates=2,
        horizon=4,
        device="cpu",
        arch="perceptive_conv2d",
        hidden_dims=(128, 64),
        init_std=0.10,
        min_std=0.02,
        max_std=0.25,
        num_learning_epochs=2,
        num_mini_batches=2,
        use_symmetry=True,
        checkpoint_interval=2,
        export_interval=2,
        watchdog_enabled=False,
    )
    res1 = run_v3_ppo_loop(task, action_map, out_dir, cfg_conv, symmetry_fn=_sym_fn)
    assert res1["last_update"] == 2
    assert res1["last_export"]["metadata"]["arch"] == "perceptive_conv2d"
    assert res1["last_export"]["ort_parity_max_abs_rad"]["overall"] < 1e-5
    assert (out_dir / "resume.pt").is_file()

    # Verify resume works cleanly for +1 update.
    cfg_conv_resume = V3PPOConfig(
        total_updates=3,
        horizon=4,
        device="cpu",
        arch="perceptive_conv2d",
        hidden_dims=(128, 64),
        init_std=0.10,
        min_std=0.02,
        max_std=0.25,
        num_learning_epochs=2,
        num_mini_batches=2,
        use_symmetry=True,
        checkpoint_interval=3,
        export_interval=3,
        watchdog_enabled=False,
    )
    res2 = run_v3_ppo_loop(task, action_map, out_dir, cfg_conv_resume, resume_path="auto", symmetry_fn=_sym_fn)
    assert res2["last_update"] == 3
    assert all(np.isfinite(v) for v in res2["last_row"]["losses"].values())
