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


def test_v3_foothold_perceptive_actor_channels_orth_init_blind_isolation_and_no_scan_wd() -> None:
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        V3_PPO_ARCHS,
        V3FootholdPerceptiveActor,
        _apply_actor_extero_ops,
        _extract_foothold_geo_features,
    )

    assert "foothold_conv2d" in V3_PPO_ARCHS

    # 1. Verify underfoot 3x3 de-biasing & gradient channels [ch0=rel_h, ch1=dh_dx, ch2=dh_dy, ch3=valid]
    scan_flat = torch.full((2, 1, 17, 11), -0.016, dtype=torch.float32)
    scan_flat[0, 0, 6:, :] = 0.104  # +12 cm stair step ahead at ix >= 6
    scan_flat[1, 0, 6:9, :] = -1.0  # 25 cm void gap ahead
    geo = _extract_foothold_geo_features(scan_flat)
    assert tuple(geo.shape) == (2, 4, 17, 11)
    # Global vertical shift invariance on valid cells (scan + 0.15 m produces identical ch0/ch1/ch2/ch3)
    scan_shifted = torch.where(scan_flat > -0.85, scan_flat + 0.15, scan_flat)
    geo_shifted = _extract_foothold_geo_features(scan_shifted)
    assert float((geo - geo_shifted).abs().max().item()) < 1e-5
    # Underfoot patch (3:6, 4:7) has rel_h == 0.0; stair riser at ix=5->6 has sharp +0.12/0.35 dh_dx spike
    assert float(geo[0, 0, 3:6, 4:7].abs().max().item()) < 1e-6
    assert float(geo[0, 1, 5, 5].item()) == pytest.approx(0.12 / 0.35, abs=1e-5)
    # Void cells in gap have ch3==0, ch0==0, and dh_dx masked to 0 across void border
    assert float(geo[1, 3, 6:9, :].abs().max().item()) == 0.0
    assert float(geo[1, 0, 6:9, :].abs().max().item()) == 0.0
    assert float(geo[1, 1, 5, 5].item()) == 0.0

    # 2. Verify non-zero orthogonal(0.10) extero_proj gives immediate gradient flow at step 0
    torch.manual_seed(41)
    obs = _dummy_obs(batch=6, extero_valid=1.0, seed=41)
    actor = V3FootholdPerceptiveActor(
        obs,
        {"actor": ["actor"]},
        "actor",
        V3_N_JOINTS,
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.12, "std_type": "log"},
    )
    assert tuple(actor.obs_normalizer._mean.shape) == (1, V3_PROPRIO_DIM)
    assert float(actor.extero_proj.weight.abs().max().item()) > 1e-3

    obs_stair = obs.clone()
    obs_stair["actor"][:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_stair["actor"][:, V3_HEIGHT_SCAN_SLICE] = scan_flat[0].reshape(1, -1).repeat(6, 1)
    obs_flat_only = obs.clone()
    obs_flat_only["actor"][:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_flat_only["actor"][:, V3_HEIGHT_SCAN_SLICE] = -0.016

    actor.zero_grad(set_to_none=True)
    y_stair = actor(obs_stair)
    y_flat = actor(obs_flat_only)
    assert float((y_stair - y_flat).abs().max().item()) > 1e-4
    y_stair.pow(2).sum().backward()
    assert float(actor.extero_proj.weight.grad.abs().max().item()) > 1e-6
    assert max(float(p.grad.abs().max().item()) for p in actor.geo_stem.parameters() if p.grad is not None) > 1e-6
    assert max(float(p.grad.abs().max().item()) for p in actor.near_branch.parameters() if p.grad is not None) > 1e-6
    assert max(float(p.grad.abs().max().item()) for p in actor.far_branch.parameters() if p.grad is not None) > 1e-6

    # 3. Blind invariance & zero geo/conv/proj gradients when extero_valid == 0
    obs_b0 = obs_flat_only.clone()
    obs_b0["actor"][:, V3_EXTERO_VALID_SLICE] = 0.0
    obs_b0["actor"][:, V3_HEIGHT_SCAN_SLICE] = 0.0
    obs_b1 = obs_b0.clone()
    obs_b1["actor"][:, V3_HEIGHT_SCAN_SLICE] = scan_flat[0].reshape(1, -1).repeat(6, 1)

    actor.zero_grad(set_to_none=True)
    yb0 = actor(obs_b0)
    yb1 = actor(obs_b1)
    assert float((yb0 - yb1).abs().max().item()) == 0.0
    yb0.pow(2).sum().backward()
    for mod in (actor.geo_stem, actor.near_branch, actor.far_branch, actor.extero_proj):
        for p in mod.parameters():
            if p.grad is not None:
                assert float(p.grad.abs().max().item()) == 0.0

    # 4. actor_scan_weight_decay MUST be skipped for V3FootholdPerceptiveActor
    w_before = actor.extero_proj.weight.detach().clone()
    _apply_actor_extero_ops(type("_StubPPO", (), {"actor": actor})(), weight_decay=0.5)
    assert float((actor.extero_proj.weight - w_before).abs().max().item()) == 0.0


def test_v3_foothold_perceptive_actor_onnx_opset17_parity_ort_ops_and_extero_probe(tmp_path: Path) -> None:
    import onnx
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        V3FootholdPerceptiveActor,
        measure_onnx_extero_sensitivity,
    )

    torch.manual_seed(53)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.35, knee_bend=0.18)
    obs = _dummy_obs(batch=12, extero_valid=1.0, seed=53)
    obs["actor"][:4, V3_EXTERO_VALID_SLICE] = 0.0
    obs["actor"][:4, V3_HEIGHT_SCAN_SLICE] = 0.0
    obs["actor"][4:8, V3_HEIGHT_SCAN_SLICE] = -1.0

    actor = V3FootholdPerceptiveActor(
        obs,
        {"actor": ["actor"]},
        "actor",
        V3_N_JOINTS,
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.12, "std_type": "log"},
    )
    for k in range(8):
        actor.update_normalization(_dummy_obs(batch=16, extero_valid=1.0, seed=500 + k))

    onnx_path = tmp_path / "foothold_actor.onnx"
    receipt = export_v3_onnx(
        actor,
        action_map,
        onnx_path,
        obs["actor"],
        metadata={"arch": "foothold_conv2d"},
        receipt_path=tmp_path / "foothold_policy.json",
        atol=2e-5,
    )
    assert receipt["ort_parity_max_abs_rad"]["overall"] < 2e-5
    assert receipt["metadata"]["arch"] == "foothold_conv2d"

    # Verify opset-17, exact frozen IO ABI (obs[batch, 458] -> targets[batch, 18]), and Rust ort-safe opset-17 op allowlist
    model_proto = onnx.load(str(onnx_path))
    opsets = [(imp.domain, imp.version) for imp in model_proto.opset_import]
    assert ("", 17) in opsets
    allowed_ops = {
        "Constant", "ConstantOfShape", "Shape", "Gather", "Unsqueeze", "Concat", "Reshape", "Slice",
        "Conv", "Elu", "AveragePool", "Flatten", "Gemm", "MatMul", "Add", "Sub",
        "Mul", "Div", "Clip", "Greater", "Less", "Equal", "Not", "Where", "Cast", "ReduceSum", "Max", "Min",
        "Identity", "Transpose", "Squeeze",
    }
    used_ops = {node.op_type for node in model_proto.graph.node}
    forbidden = used_ops - allowed_ops
    assert not forbidden, f"Unexpected ONNX ops (Rust ort risk): {sorted(forbidden)}"
    assert "Einsum" not in used_ops and "Pad" not in used_ops

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].name == "obs"
    assert sess.get_inputs()[0].shape[1] == V3_OBS_DIM
    assert sess.get_outputs()[0].name == "targets"
    assert sess.get_outputs()[0].shape[1] == V3_N_JOINTS

    # Verify measure_onnx_extero_sensitivity runs cleanly & confirms blind invariance
    sens_json = tmp_path / "extero_sens.json"
    sens = measure_onnx_extero_sensitivity(onnx_path, batch_size=64, mode="locomotion", vx=0.45, out_json=sens_json)
    assert sens_json.is_file()
    for key in ("stair12cm_mean_deg", "stair12cm_max_deg", "gap25cm_mean_deg", "gap25cm_max_deg", "blind_diff_max_deg"):
        assert key in sens and np.isfinite(sens[key])
    assert sens["blind_diff_max_deg"] < 1e-4
    assert sens["stair12cm_max_deg"] > 0.0 and sens["gap25cm_max_deg"] > 0.0


def test_v3_dual_critic_gae_and_teacher_student_dagger_ppo(tmp_path: Path) -> None:
    torch.manual_seed(61)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.30, knee_bend=0.18)

    class _DualTeacherTinyTask:
        def __init__(self, n: int = 8) -> None:
            self.n = n
            self.step_idx = 0

        def observe(self) -> TensorDict:
            td = _dummy_obs(batch=self.n, priv_dim=16, extero_valid=1.0, seed=700 + self.step_idx)
            clean_actor = td["actor"].clone()
            # Corrupt student obs with blind dropout on half the envs while teacher_actor stays clean
            td["actor"][: self.n // 2, V3_EXTERO_VALID_SLICE] = 0.0
            td["actor"][: self.n // 2, V3_HEIGHT_SCAN_SLICE] = 0.0
            td["teacher_actor"] = clean_actor
            return td

        def step(self, actions: torch.Tensor):
            self.step_idx += 1
            obs = self.observe()
            rew_task = 0.8 - 0.1 * actions[:, 6:].pow(2).mean(dim=-1)
            rew_reg = -0.2 * actions.pow(2).mean(dim=-1)
            rew = rew_task + 0.35 * rew_reg
            done = torch.zeros(self.n, dtype=torch.bool)
            timeout = torch.zeros(self.n, dtype=torch.float32)
            return obs, obs, rew, done, timeout, {
                "primary_metric_mean": torch.full((self.n,), 0.6),
                "rew_task": rew_task,
                "rew_reg": rew_reg,
            }

        def snapshot(self) -> dict[str, int]:
            return {"step_idx": self.step_idx}

        def restore(self, snap: dict[str, int]) -> None:
            self.step_idx = int(snap["step_idx"])

    def _sym_with_teacher(env=None, obs=None, actions=None):
        del env
        obs_out = None
        if obs is not None:
            m = obs.clone()
            m["actor"] = mirror_v3_actor_obs(obs["actor"], flip_gait_clock=True)
            if "teacher_actor" in obs.keys():
                m["teacher_actor"] = mirror_v3_actor_obs(obs["teacher_actor"], flip_gait_clock=True)
            obs_out = torch.cat((obs, m), dim=0)
        act_out = torch.cat((actions, mirror_v3_actions(actions)), dim=0) if actions is not None else None
        return obs_out, act_out

    # 1. Dual-Critic (V_task + V_reg) with V3FootholdPerceptiveActor
    task_dc = _DualTeacherTinyTask(n=8)
    dc_dir = tmp_path / "dual_critic_run"
    cfg_dc = V3PPOConfig(
        total_updates=2,
        horizon=4,
        device="cpu",
        arch="foothold_conv2d",
        hidden_dims=(128, 64),
        use_dual_critic=True,
        dual_critic_reg_weight=0.35,
        init_std=0.10,
        min_std=0.02,
        max_std=0.25,
        num_learning_epochs=2,
        num_mini_batches=2,
        checkpoint_interval=2,
        export_interval=2,
        watchdog_enabled=False,
    )
    ppo_check = build_v3_ppo(task_dc, cfg_dc, task_dc.observe())
    assert tuple(ppo_check.critic(task_dc.observe()).shape) == (8, 2)
    res_dc = run_v3_ppo_loop(task_dc, action_map, dc_dir, cfg_dc)
    assert res_dc["last_update"] == 2
    assert "value_task" in res_dc["last_row"]["losses"] and "value_reg" in res_dc["last_row"]["losses"]
    assert all(np.isfinite(v) for v in res_dc["last_row"]["losses"].values())

    # 2. Teacher-Student DAgger + PPO with symmetry & linear annealing
    teacher_ckpt = dc_dir / "resume.pt"
    assert teacher_ckpt.is_file()
    student_dir = tmp_path / "student_dagger_run"
    cfg_st = V3PPOConfig(
        total_updates=3,
        horizon=4,
        device="cpu",
        arch="foothold_conv2d",
        hidden_dims=(128, 64),
        teacher_ckpt_path=str(teacher_ckpt),
        dagger_coef_start=1.5,
        dagger_coef_end=0.0,
        dagger_decay_updates=2,
        use_symmetry=True,
        init_std=0.10,
        min_std=0.02,
        max_std=0.25,
        num_learning_epochs=2,
        num_mini_batches=2,
        checkpoint_interval=3,
        export_interval=3,
        watchdog_enabled=False,
    )
    res_st = run_v3_ppo_loop(_DualTeacherTinyTask(n=8), action_map, student_dir, cfg_st, symmetry_fn=_sym_with_teacher)
    assert res_st["last_update"] == 3
    assert "dagger" in res_st["last_row"]["losses"]
    assert np.isfinite(res_st["last_row"]["losses"]["dagger"])
    # At update 3 with decay_updates=2, dagger_coef has annealed strictly to 0.0
    assert res_st["last_row"]["dagger_coef"] == pytest.approx(0.0, abs=1e-9)
    assert res_st["last_export"]["ort_parity_max_abs_rad"]["overall"] < 2e-5


def test_v3_standup_r2_fixtures_dual_critic_anti_stagnation_and_cli(tmp_path: Path) -> None:
    import json
    from types import SimpleNamespace
    from experiments.goose_v03_ppo.v3.standup import colab_run as su_colab
    from experiments.goose_v03_ppo.v3.standup import fixtures as su_fix
    from experiments.goose_v03_ppo.v3.standup import train as su_train
    from experiments.goose_v03_ppo.v3.standup.task import V3HostStandupTask
    from experiments.goose_v03_ppo.v3.terrain_arena import V3CPUTerrainWorld

    # 1. Verify deep_folded joint pose sampler hits exact R2 folded-leg envelope
    cpu_w = V3CPUTerrainWorld(mass="light", tile_id="flat_micro", arena=False, seed=17)
    rng = np.random.default_rng(7)
    for _ in range(8):
        p = su_fix._sample_joint_pose(cpu_w, rng, style="deep_folded")
        assert -2.85 <= p[8] <= -1.99
        assert 1.99 <= p[14] <= 2.85
        assert 1.29 <= p[9] <= 2.00
        assert -2.00 <= p[15] <= -1.29

    # 2. Fast-smoke R2 fixture generation verifies all 5 R2 buckets
    r2_path = tmp_path / "standup_r2_smoke.npz"
    su_fix.generate_standup_fixtures(r2_path, seed=17, fast_smoke=True, workers=1, variant="r2")
    meta = json.loads(r2_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["variant"] == "r2"
    assert meta["by_r2_bucket"]["deep_folded"] >= 1
    assert meta["by_r2_bucket"]["step_edge_wedged"] >= 1
    assert meta["by_r2_bucket"]["steep_slope_supine_side"] >= 1
    assert meta["by_r2_bucket"]["trench_cobble_clutter"] >= 1
    assert meta["by_r2_bucket"]["flat_baseline"] >= 1

    # 3. V3HostStandupTask(use_dual_critic=True): ROM/SP faults do NOT terminate; anti-stagnation -0.45 fires; supine roll rewards active roll
    spec = spec_for("light", load_model("light"))

    class _MockStandupWorld:
        def __init__(self, num_envs: int = 4) -> None:
            self.device = "cpu"
            self.num_envs = num_envs
            self.spec = spec
            self.mass = "light"
            self.layout = SimpleNamespace(tiles=[SimpleNamespace(tile_id="flat_micro", center_xy=(0.0, 0.0))])
            self.qpos = torch.zeros((num_envs, 27), dtype=torch.float32)
            self.qpos[:, 3] = 1.0
            self.qvel = torch.zeros((num_envs, 26), dtype=torch.float32)
            self.torso_com = torch.zeros((num_envs, 3), dtype=torch.float32)
            self.torso_com[:, 2] = 0.32
            self.torso_xipos = self.torso_com.clone()
            self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1, 1)
            self.foot_pos = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
            self.foot_pos[:, 0, 1] = -0.135
            self.foot_pos[:, 1, 1] = 0.135
            self.foot_up = torch.ones((num_envs, 2), dtype=torch.float32)
            self.raw_height_scan = torch.full((num_envs, V3_HEIGHT_SCAN_DIM), -0.012, dtype=torch.float32)
            self.foot_load_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.foot_normal_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.head_bill_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.other_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.torso_xipos_z_sub = torch.full((num_envs, 2), 0.32, dtype=torch.float32)
            self.head_z_sub = torch.full((num_envs, 2), 0.55, dtype=torch.float32)
            self.self_pen_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.rom_excess_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.pos_power_sub = torch.full((num_envs, 2), 50.0, dtype=torch.float32)
            self.thermal = torch.zeros((num_envs, V3_N_JOINTS), dtype=torch.float32)
            self.leg_guard_gain = torch.ones((num_envs, 12), dtype=torch.float32)
            self.env_friction_scale = torch.ones(num_envs, dtype=torch.float32)
            self.env_damping_scale = torch.ones(num_envs, dtype=torch.float32)
            self.invalid = torch.zeros(num_envs, dtype=torch.bool)
            self.overflow = torch.zeros(num_envs, dtype=torch.int32)
            self.sensor_dr = SimpleNamespace(env_blind=torch.zeros(num_envs, dtype=torch.bool))

        def set_torso_wrench(self, wrench: torch.Tensor) -> None:
            del wrench

        def reset(self, mask: torch.Tensor, poses: torch.Tensor, vels: torch.Tensor, *, tile_ids=None) -> None:
            del tile_ids
            self.qpos[mask] = poses[mask]
            self.qvel[mask] = vels[mask]
            self.torso_com[mask, :2] = poses[mask, :2]
            self.torso_xipos[mask] = self.torso_com[mask]

        def step(self, target: torch.Tensor, *, apply_sensor_dr: bool = True, apply_dynamic_perturb: bool = False):
            del target, apply_sensor_dr, apply_dynamic_perturb
            return torch.ones((self.num_envs, 1), dtype=torch.float32), self.raw_height_scan.clone()

        def snapshot(self) -> dict:
            return {"qpos": self.qpos.clone(), "qvel": self.qvel.clone()}

        def restore(self, state: dict) -> None:
            self.qpos.copy_(state["qpos"])
            self.qvel.copy_(state["qvel"])

    world = _MockStandupWorld(num_envs=4)
    task = V3HostStandupTask(
        world,
        fixtures_path=r2_path,
        polish_mode=False,
        use_dual_critic=True,
        dual_critic_reg_weight=0.35,
        disable_pull=True,
        seed=17,
    )
    assert task.terminate_on_rom_sp is False
    # Env 0: ROM excess 0.15 rad, Env 1: self-penetration -0.02 m -> neither terminates in R2 dual-critic!
    # Env 2: stagnant fallen (age=80, up=0.0, qd=0, torso on floor, feet off floor)
    # Env 3: supine rolling actively (age=80, up=0.0, qvel_roll=2.0, qd=1.0, torso on floor, feet off floor)
    task.age[:] = 80
    task.hb_unloaded[:] = True
    task.in_stand_mode[:] = False
    task.best_com_h[:] = 0.20
    task.best_up[:] = 0.20
    world.torso_rot[:, :, :] = torch.eye(3)
    world.torso_rot[2, 2, 2] = 0.0
    world.torso_rot[3, 2, 2] = 0.0
    world.torso_com[:, 2] = 0.12
    world.qpos[:, 2] = 0.12
    world.other_force_sub[2:, :] = 50.0
    world.foot_load_sub[2:, :, :] = 0.0
    world.foot_normal_sub[2:, :, :] = 0.0
    world.qvel[:] = 0.0
    world.qvel[3, 3] = 2.0
    world.qvel[3, task.vadr] = 1.0
    world.rom_excess_sub[:] = 0.0
    world.rom_excess_sub[0, :] = 0.15
    world.self_pen_sub[:] = 0.0
    world.self_pen_sub[1, :] = -0.02
    world.head_bill_force_sub[:] = 0.0
    _, _, _, done, _, stats = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done[0]) is False and bool(done[1]) is False, "R2 Dual-Critic MUST NOT terminate on ROM or SP faults!"
    assert "rew_task" in stats and "rew_reg" in stats
    assert float(stats["rew_task"][2].item()) < 0.0, "Stagnant fallen env must receive -0.45 anti-stagnation penalty!"
    assert float(stats["rew_task"][3].item()) > float(stats["rew_task"][2].item()) + 0.5, "Active supine roll must beat stagnation!"

    # 4. StandUp R2 CLI flags
    t_args = su_train.build_parser().parse_args(
        ["--arch", "foothold_conv2d", "--dual-critic", "--fixture-variant", "r2", "--actor-scan-weight-decay", "0.0", "--blind-dropout", "0.15"]
    )
    hp = su_train.resolve_standup_train_hparams(t_args)
    assert hp["arch"] == "foothold_conv2d"
    assert hp["use_dual_critic"] is True
    assert hp["actor_scan_weight_decay"] == 0.0
    assert hp["blind_dropout_prob"] == pytest.approx(0.15)
    assert hp["actor_scan_init_scale"] is None
    c_args = su_colab.build_parser().parse_args(
        ["--arch", "foothold_conv2d", "--dual-critic", "--fixture-variant", "r2", "--actor-scan-weight-decay", "0.0", "--blind-dropout", "0.15"]
    )
    assert c_args.arch == "foothold_conv2d" and c_args.dual_critic is True and c_args.fixture_variant == "r2"


def test_v3_loco_and_run_4lane_curriculum_phase_release_and_pipeline_cli() -> None:
    from types import SimpleNamespace
    from experiments.goose_v03_ppo.v3.locomotion import colab_run as loco_colab
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.locomotion.task import LOCO_PRIVILEGED_DIM, V3LocomotionTask
    from experiments.goose_v03_ppo.v3.run import colab_run as run_colab
    from experiments.goose_v03_ppo.v3.run import train as run_train
    from experiments.goose_v03_ppo.v3.run.task import RUN_PRIVILEGED_DIM, V3RunTask, V3RunTaskConfig
    from experiments.goose_v03_ppo.v3.terrain_arena import V3_TERRAIN_CATEGORIES
    from experiments.goose_v03_ppo.v3.test_v3_locomotion import _FakeLocoWorld

    all_cats_13 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",)

    def _make_13tile_world(n: int = 256) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_13)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    # 1. Locomotion 4-lane parallel curriculum at Update 0 + clean teacher_actor + terrain-gated phase release
    lw = _make_13tile_world(256)
    lw.sensor_dr.env_blind[:128] = True
    ltask = V3LocomotionTask(lw, parallel_lanes=True, include_teacher_obs=True, seed=17)
    lane_counts = [int((ltask.env_lane_id == li).sum().item()) for li in range(4)]
    assert all(c > 20 for c in lane_counts), f"All 4 lanes must be active at Update 0, got {lane_counts}"
    obs_l = ltask.observe()
    assert obs_l["privileged"].shape[-1] == LOCO_PRIVILEGED_DIM
    assert "teacher_actor" in obs_l.keys()
    # Student blind envs have extero_valid=0, while teacher_actor stays clean extero_valid=1
    assert float(obs_l["actor"][:128, V3_EXTERO_VALID_SLICE].max().item()) == 0.0
    assert float(obs_l["teacher_actor"][:128, V3_EXTERO_VALID_SLICE].min().item()) == 1.0

    # Verify stats log all 4 lanes & snapshot/restore preserves independent lane_level
    _, _, _, _, _, lstats = ltask.step(torch.zeros((256, V3_N_JOINTS), dtype=torch.float32))
    for k in ("lane0_flat_mean", "lane1_slope_mean", "lane2_stair_mean", "lane3_gap_mean", "lane_lvl0_mean", "lane_lvl1_mean", "lane_lvl2_mean", "lane_lvl3_mean"):
        assert k in lstats
    ltask.lane_level[:] = torch.tensor([0.8, 0.4, 0.25, 0.1])
    snap_l = ltask.snapshot()
    ltask.lane_level.zero_()
    ltask.restore(snap_l)
    assert torch.allclose(ltask.lane_level, torch.tensor([0.8, 0.4, 0.25, 0.1]))

    # 1b. Terrain-Gated Phase Release check on Locomotion:
    # Env 0 (flat, obstacle_active=False) vs Env 1 (+12 cm stair ahead, obstacle_active=True)
    # Both trigger a "wrong-half" left touchdown (clock_cos = +0.90) with short air=5 ticks:
    # Env 0 gets penalized heavily (chatter/wrong_half_td), while Env 1 releases wrong_half_td & gets higher reward!
    pw = _make_13tile_world(2)
    ptask = V3LocomotionTask(pw, parallel_lanes=False, seed=17)
    ptask.env_cat_id[:] = 0  # flat_micro
    ptask.in_stand[:] = False
    ptask.command[:, 0] = 0.45
    ptask.command[:, 1] = 0.0
    ptask.command[:, 2] = 0.0
    ptask.command[:, 3] = 0.326
    ptask.command[:, 12] = 1.0
    ptask.seg_steps[:] = 20
    ptask.phase[:] = 0.20  # cos(0.20) ~ +0.98 -> wrong half for left touchdown
    ptask.prev_foot_contact[:] = torch.tensor([[False, True], [False, True]])
    ptask.air_ticks[:] = torch.tensor([[5, 0], [5, 0]])
    ptask.peak_clean_air_ticks[:] = torch.tensor([[3, 0], [3, 0]])
    ptask.peak_swing_clear[:] = torch.tensor([[0.030, 0.0], [0.030, 0.0]])
    ptask.last_stance_ticks[:] = torch.tensor([[6, 6], [6, 6]])
    pw.foot_load_sub[:, :, 0] = 60.0  # Left touchdown now
    pw.foot_load_sub[:, :, 1] = 60.0
    pw.foot_normal_sub[:] = pw.foot_load_sub
    pw.qvel[:, 0] = 0.45
    pw.raw_height_scan[:] = -0.016
    stair_grid = pw.raw_height_scan[1].view(17, 11).clone()
    stair_grid[6:, :] = -0.016 + 0.12
    pw.raw_height_scan[1] = stair_grid.reshape(-1)
    _, _, rew_pr, _, _, _ = ptask.step(torch.zeros((2, V3_N_JOINTS), dtype=torch.float32))
    assert float(rew_pr[1].item()) > float(rew_pr[0].item()) + 1.5, (
        f"Terrain-gated phase release must free wrong_half_td on +12 cm stair: obs={rew_pr[1]:.3f}, flat={rew_pr[0]:.3f}"
    )

    # 2. Run 4-lane parallel curriculum at Update 0 + clean teacher_actor + frozen 229-D priv
    rw = _make_13tile_world(256)
    rtask = V3RunTask(rw, V3RunTaskConfig(parallel_lanes=True, include_teacher_obs=True, seed=17))
    r_counts = [int((rtask.env_lane_id == li).sum().item()) for li in range(4)]
    assert all(c > 20 for c in r_counts), f"All 4 Run lanes must be active at Update 0, got {r_counts}"
    obs_r = rtask.observe()
    assert obs_r["privileged"].shape[-1] == RUN_PRIVILEGED_DIM
    assert "teacher_actor" in obs_r.keys()
    _, _, _, _, _, rstats = rtask.step(torch.zeros((256, V3_N_JOINTS), dtype=torch.float32))
    for k in ("lane0_flat_mean", "lane1_slope_mean", "lane2_stair_mean", "lane3_gap_mean", "lane_lvl0_mean", "lane_lvl1_mean", "lane_lvl2_mean", "lane_lvl3_mean"):
        assert k in rstats
    rtask.lane_level[:] = torch.tensor([0.7, 0.5, 0.3, 0.15])
    snap_r = rtask.snapshot()
    rtask.lane_level.zero_()
    rtask.restore(snap_r)
    assert torch.allclose(rtask.lane_level, torch.tensor([0.7, 0.5, 0.3, 0.15]))

    # 3. Verify Teacher-Student CLI presets & single-job chained Colab commands for Loco & Run
    lt_hp = loco_train.resolve_locomotion_hparams(loco_train.build_parser().parse_args(["--pipeline-stage", "oracle_teacher"]))
    assert lt_hp["arch"] == "foothold_conv2d" and lt_hp["blind_dropout_prob"] == 0.0 and lt_hp["height_noise_std_m"] == 0.002 and lt_hp["patch_mask_prob"] == 0.0 and lt_hp["actor_scan_weight_decay"] == 0.0 and lt_hp["parallel_lanes"] is True
    ls_hp = loco_train.resolve_locomotion_hparams(loco_train.build_parser().parse_args(["--pipeline-stage", "student_dagger", "--teacher-ckpt", "t.pt"]))
    assert ls_hp["arch"] == "foothold_conv2d" and ls_hp["blind_dropout_prob"] == 0.15 and ls_hp["height_noise_std_m"] == 0.012 and ls_hp["patch_mask_prob"] == 0.20 and ls_hp["dagger_coef_start"] == 1.0 and ls_hp["dagger_decay_updates"] == 200 and ls_hp["friction_range"] == (0.30, 1.40) and ls_hp["damping_scale_range"] == (0.85, 1.15)
    _, loco_cmds = loco_colab.build_loco_colab_cmds(loco_colab.build_parser().parse_args(["--pipeline-stage", "teacher_student"]))
    loco_joined = "\n".join(loco_cmds)
    assert "--pipeline-stage oracle_teacher" in loco_joined and "--pipeline-stage student_dagger" in loco_joined and "--measure-extero" in loco_joined

    rt_hp = run_train.resolve_run_train_hparams(run_train.build_parser().parse_args(["--pipeline-stage", "oracle_teacher"]))
    assert rt_hp["arch"] == "foothold_conv2d" and rt_hp["blind_dropout_prob"] == 0.0 and rt_hp["height_noise_std_m"] == 0.002 and rt_hp["actor_scan_weight_decay"] == 0.0 and rt_hp["parallel_lanes"] is True
    rs_hp = run_train.resolve_run_train_hparams(run_train.build_parser().parse_args(["--pipeline-stage", "student_dagger", "--teacher-ckpt", "t.pt"]))
    assert rs_hp["arch"] == "foothold_conv2d" and rs_hp["blind_dropout_prob"] == 0.15 and rs_hp["dagger_coef_start"] == 1.0 and rs_hp["dagger_decay_updates"] == 200 and rs_hp["friction_range"] == (0.30, 1.40)
    _, run_cmds = run_colab.build_run_colab_cmds(run_colab.build_parser().parse_args(["--pipeline-stage", "teacher_student"]))
    run_joined = "\n".join(run_cmds)
    assert "--pipeline-stage oracle_teacher" in run_joined and "--pipeline-stage student_dagger" in run_joined and "--measure-extero" in run_joined


def test_v3_foothold_microbatch_equivalence_lightweight_critic_and_cli_flags() -> None:
    import copy
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3FootholdPerceptiveActor
    from experiments.goose_v03_ppo.v3.locomotion import colab_run as loco_colab
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.run import colab_run as run_colab
    from experiments.goose_v03_ppo.v3.run import train as run_train
    from experiments.goose_v03_ppo.v3.standup import colab_run as su_colab
    from experiments.goose_v03_ppo.v3.standup import train as su_train

    def _sym_fn(env=None, obs=None, actions=None):
        del env
        obs_out = None
        if obs is not None:
            m = obs.clone()
            m["actor"] = mirror_v3_actor_obs(obs["actor"], flip_gait_clock=True)
            obs_out = torch.cat((obs, m), dim=0)
        act_out = torch.cat((actions, mirror_v3_actions(actions)), dim=0) if actions is not None else None
        return obs_out, act_out

    # Build two identical foothold_conv2d Dual-Critic + Symmetry + normalize_advantage_per_mini_batch PPO instances:
    # one unchunked (max_micro_batch_size=0) and one chunked with uneven chunks (max_micro_batch_size=6 -> orig_chunk=3 on 16-sample minibatch -> slices 3,3,3,3,3,1!).
    obs0 = _dummy_obs(batch=8, priv_dim=16, extero_valid=1.0, seed=101)
    cfg_full = V3PPOConfig(
        total_updates=1,
        horizon=4,
        device="cpu",
        arch="foothold_conv2d",
        hidden_dims=(64, 32),
        use_dual_critic=True,
        dual_critic_reg_weight=0.35,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.25,
        normalize_advantage_per_mini_batch=True,
        num_learning_epochs=1,
        num_mini_batches=2,
        max_micro_batch_size=0,
        use_amp=False,
        init_std=0.12,
        min_std=0.02,
        max_std=0.30,
    )
    cfg_chunk = V3PPOConfig(
        total_updates=1,
        horizon=4,
        device="cpu",
        arch="foothold_conv2d",
        hidden_dims=(64, 32),
        use_dual_critic=True,
        dual_critic_reg_weight=0.35,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.25,
        normalize_advantage_per_mini_batch=True,
        num_learning_epochs=1,
        num_mini_batches=2,
        max_micro_batch_size=6,  # sym_factor=2 -> orig_chunk=3 across 16-sample minibatch (uneven tail!)
        use_amp=False,
        init_std=0.12,
        min_std=0.02,
        max_std=0.30,
    )
    torch.manual_seed(77)
    ppo_full = build_v3_ppo(None, cfg_full, obs0, symmetry_fn=_sym_fn)
    torch.manual_seed(77)
    ppo_chunk = build_v3_ppo(None, cfg_chunk, obs0, symmetry_fn=_sym_fn)

    # 1. Verify high-res stride-1 actor + lightweight stride-2 V3PerceptiveConvActor critic with non-zero orthogonal extero_proj
    assert isinstance(ppo_full.actor, V3FootholdPerceptiveActor)
    assert isinstance(ppo_full.critic, V3PerceptiveConvActor)
    assert float(ppo_full.critic.extero_proj.weight.abs().max().item()) > 1e-3

    # Ensure bit-identical initial weights
    ppo_chunk.actor.load_state_dict(copy.deepcopy(ppo_full.actor.state_dict()))
    ppo_chunk.critic.load_state_dict(copy.deepcopy(ppo_full.critic.state_dict()))

    # Feed identical rollout into both storages
    with torch.no_grad():
        for step_i in range(cfg_full.horizon):
            ob = _dummy_obs(batch=8, priv_dim=16, extero_valid=1.0, seed=200 + step_i)
            torch.manual_seed(300 + step_i)
            a_f = ppo_full.act(ob)
            torch.manual_seed(300 + step_i)
            a_c = ppo_chunk.act(ob)
            assert torch.allclose(a_f, a_c)
            rew_dual = torch.stack((torch.full((8,), 0.4 + 0.1 * step_i), torch.full((8,), -0.15)), dim=-1)
            done = torch.zeros(8, dtype=torch.bool)
            ppo_full.process_env_step(ob, rew_dual, done, {})
            ppo_chunk.process_env_step(ob, rew_dual, done, {})
        ob_last = _dummy_obs(batch=8, priv_dim=16, extero_valid=1.0, seed=299)
        ppo_full.compute_returns(ob_last)
        ppo_chunk.compute_returns(ob_last)

    # Run identical shuffled minibatch update on both
    torch.manual_seed(999)
    loss_full = ppo_full.update()
    torch.manual_seed(999)
    loss_chunk = ppo_chunk.update()

    # 2. Assert exact loss & parameter-update equivalence between full minibatch and uneven micro-batch grad accum!
    for k in ("value", "value_task", "value_reg", "surrogate", "entropy", "symmetry"):
        assert k in loss_full and k in loss_chunk
        assert np.isfinite(loss_chunk[k])
        assert loss_full[k] == pytest.approx(loss_chunk[k], abs=1e-5), f"Mismatch on loss[{k}]: {loss_full[k]} vs {loss_chunk[k]}"

    for (n1, p1), (n2, p2) in zip(ppo_full.actor.named_parameters(), ppo_chunk.actor.named_parameters(), strict=True):
        assert n1 == n2 and torch.isfinite(p2).all()
        diff = float((p1 - p2).abs().max().item())
        assert diff < 5e-5, f"Actor param {n1} diverged under micro-batching: max_abs={diff}"
    for (n1, p1), (n2, p2) in zip(ppo_full.critic.named_parameters(), ppo_chunk.critic.named_parameters(), strict=True):
        assert n1 == n2 and torch.isfinite(p2).all()
        diff = float((p1 - p2).abs().max().item())
        assert diff < 5e-5, f"Critic param {n1} diverged under micro-batching: max_abs={diff}"

    # 3. Verify --num-mini-batches, --max-micro-batch, --no-amp CLI flags across StandUp, Loco, Run
    for mod in (su_train, su_colab, loco_train, loco_colab, run_train, run_colab):
        a_def = mod.build_parser().parse_args([])
        assert a_def.num_mini_batches == 4 and a_def.max_micro_batch == 4096 and a_def.no_amp is False
        a_ov = mod.build_parser().parse_args(["--num-mini-batches", "8", "--max-micro-batch", "2048", "--no-amp"])
        assert a_ov.num_mini_batches == 8 and a_ov.max_micro_batch == 2048 and a_ov.no_amp is True


def test_v3_cross_arch_proprio_backbone_warmstart_conv2d_to_foothold(tmp_path: Path) -> None:
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        V3FootholdPerceptiveActor,
        current_v3_actor_std,
        load_v3_weights,
    )

    torch.manual_seed(131)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.35, knee_bend=0.18)

    # 1. Build walk_v3_s15-shaped V3PerceptiveConvActor + Critic with realistic non-zero MLP weights & normalizer stats
    obs0 = _dummy_obs(batch=16, priv_dim=230, extero_valid=1.0, seed=131)
    cfg_src = V3PPOConfig(
        total_updates=1,
        horizon=4,
        device="cpu",
        arch="perceptive_conv2d",
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=0.04,
        min_std=0.015,
        max_std=0.30,
    )
    ppo_src = build_v3_ppo(None, cfg_src, obs0)
    for step_i in range(12):
        b = _dummy_obs(batch=32, priv_dim=230, extero_valid=1.0, seed=400 + step_i)
        ppo_src.actor.update_normalization(b)
        ppo_src.critic.update_normalization(b)
    # Give source MLP tail realistic non-zero weights (build_v3_ppo zeroes tail) while extero_proj stays near-zero like s15
    tail_src = [m for m in ppo_src.actor.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        tail_src.weight.normal_(0.0, 0.12)
        tail_src.bias.normal_(0.0, 0.05)

    ckpt_path = tmp_path / "walk_v3_s15_best_resume.pt"
    torch.save({"ppo": ppo_src.save(), "update": 1200}, ckpt_path)

    # 2. Build fresh foothold_conv2d PPO and cross-arch load from V3PerceptiveConvActor checkpoint
    cfg_dst = V3PPOConfig(
        total_updates=1,
        horizon=4,
        device="cpu",
        arch="foothold_conv2d",
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=0.08,
        min_std=0.015,
        max_std=0.16,
    )
    ppo_dst = build_v3_ppo(None, cfg_dst, obs0)
    assert isinstance(ppo_dst.actor, V3FootholdPerceptiveActor)

    load_v3_weights(ppo_dst, ckpt_path, init_std=0.08)

    # 3. Verify exact proprio/cmd/MLP/normalizer transfer, zeroed col 270, orthogonal(0.05) extero_proj, std=0.08
    w_src = ppo_src.actor.proprio_cmd_encoder[0].weight
    w_dst = ppo_dst.actor.proprio_cmd_encoder[0].weight
    assert torch.allclose(w_dst[:, :270], w_src)
    assert float(w_dst[:, 270].abs().max().item()) == 0.0
    assert torch.allclose(ppo_dst.actor.obs_normalizer._mean, ppo_src.actor.obs_normalizer._mean)
    assert torch.allclose(ppo_dst.critic.obs_normalizer._mean, ppo_src.critic.obs_normalizer._mean)
    assert float(ppo_dst.actor.extero_proj.weight.norm().item()) > 0.1
    assert float(ppo_dst.actor.extero_proj.bias.abs().max().item()) == 0.0
    assert float(current_v3_actor_std(ppo_dst).mean().item()) == pytest.approx(0.08, abs=1e-5)

    # 4. Flat-terrain output delta MUST be bounded (< 0.18 rad for R3 extero_proj_gain=0.30; blind delta == 0.0!)
    obs_flat = _dummy_obs(batch=16, priv_dim=230, extero_valid=1.0, seed=909)
    obs_flat["actor"][:, V3_HEIGHT_SCAN_SLICE] = -0.016
    obs_blind = obs_flat.clone()
    obs_blind["actor"][:, V3_EXTERO_VALID_SLICE] = 0.0
    obs_blind["actor"][:, V3_HEIGHT_SCAN_SLICE] = 0.0

    ppo_src.actor.eval()
    ppo_dst.actor.eval()
    with torch.no_grad():
        raw_src = ppo_src.actor(obs_flat, stochastic_output=False)
        raw_dst = ppo_dst.actor(obs_flat, stochastic_output=False)
        tgt_src = action_map(raw_src, obs_flat["actor"])
        tgt_dst = action_map(raw_dst, obs_flat["actor"])
        flat_delta_rad = float((tgt_dst - tgt_src).abs().max().item())
        flat_delta_raw = float((raw_dst - raw_src).abs().max().item())

        raw_src_b = ppo_src.actor(obs_blind, stochastic_output=False)
        raw_dst_b = ppo_dst.actor(obs_blind, stochastic_output=False)
        blind_delta = float((raw_dst_b - raw_src_b).abs().max().item())

    assert float(raw_src.abs().max().item()) > 0.05, "Sanity check: source policy output must be non-trivial"
    assert blind_delta < 1e-6, f"Blind cross-arch output must match source bit-for-bit, got {blind_delta}"
    assert flat_delta_rad < 0.18, f"Flat cross-arch target delta {flat_delta_rad:.4f} rad exceeded 0.18 rad"
    assert flat_delta_raw < 0.40, f"Flat cross-arch raw action delta {flat_delta_raw:.4f} exceeded 0.40"

    # 5. First backward pass on perceptive stair obs MUST deliver non-zero gradients to geo_stem, near_branch, far_branch
    ppo_dst.actor.train()
    ppo_dst.actor.zero_grad(set_to_none=True)
    obs_stair = obs_flat.clone()
    stair_grid = torch.full((16, 17, 11), -0.016, dtype=torch.float32)
    stair_grid[:, 6:, :] = 0.104
    obs_stair["actor"][:, V3_HEIGHT_SCAN_SLICE] = stair_grid.reshape(16, -1)
    y_st = ppo_dst.actor(obs_stair, stochastic_output=False)
    y_st.pow(2).sum().backward()
    assert max(float(p.grad.abs().max().item()) for p in ppo_dst.actor.geo_stem.parameters() if p.grad is not None) > 1e-6
    assert max(float(p.grad.abs().max().item()) for p in ppo_dst.actor.near_branch.parameters() if p.grad is not None) > 1e-6
    assert max(float(p.grad.abs().max().item()) for p in ppo_dst.actor.far_branch.parameters() if p.grad is not None) > 1e-6
    assert float(ppo_dst.actor.extero_proj.weight.grad.abs().max().item()) > 1e-6


def test_v3_step5a_loco_run_standup_gates_beamdojo_vkick_and_colab_cli(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from experiments.goose_v03_ppo.v3.locomotion import colab_run as loco_colab
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.locomotion.task import V3LocomotionTask
    from experiments.goose_v03_ppo.v3.run import colab_run as run_colab
    from experiments.goose_v03_ppo.v3.run import train as run_train
    from experiments.goose_v03_ppo.v3.run.task import (
        RUN_FAIL_PENALTY,
        RUN_LANE_CATEGORIES,
        RUN_LANE_PROBS,
        RUN_PARALLEL_FAIL_PENALTY,
        V3RunTask,
        V3RunTaskConfig,
    )
    from experiments.goose_v03_ppo.v3.standup import colab_run as su_colab
    from experiments.goose_v03_ppo.v3.terrain_arena import FLOOR_Z_BASE, V3_TERRAIN_CATEGORIES
    from experiments.goose_v03_ppo.v3.test_v3_locomotion import _FakeLocoWorld

    all_cats_13 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",)

    def _make_13tile_world(n: int = 256) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_13)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    # 1. Locomotion: softer -18.0 fail_penalty, per-lane duration gate, Lane-3 BeamDojo bootstrap, zero mid-spawns at lv<0.20
    lw_leg = _make_13tile_world(16)
    lt_leg = V3LocomotionTask(lw_leg, parallel_lanes=False, seed=17)
    assert lt_leg.fail_penalty == pytest.approx(-45.0)

    lw = _make_13tile_world(512)
    lt = V3LocomotionTask(lw, parallel_lanes=True, beamdojo_enabled=True, seed=17)
    assert lt.fail_penalty == pytest.approx(-18.0)

    # Lane-3 BeamDojo bootstrap at lane_level[3] == 0.0: routed onto flat_micro physics while keeping env_lane_id == 3!
    bd_mask = lt.virtual_beamdojo_active
    assert int(bd_mask.sum().item()) > 0, "Lane-3 BeamDojo must activate when parallel_lanes=True and lane_level[3] < 0.35"
    assert bool((lt.env_lane_id[bd_mask] == 3).all()), "BeamDojo Lane-3 envs must retain env_lane_id == 3"
    assert bool((lt.env_cat_id[bd_mask] == lt.flat_micro_cat_idx).all()), "BeamDojo Lane-3 envs must sit on safe flat_micro tile"
    # Turns off cleanly once lane_level[3] >= 0.35
    lt.lane_level[3] = 0.40
    lt.reset(torch.ones(512, dtype=torch.bool))
    assert int(lt.virtual_beamdojo_active.sum().item()) == 0
    lt.lane_level.zero_()

    # Independent per-lane survival gate (ignores poisoned global ep_gate_ok & global ep_lvl_scale!)
    lt.ep_done_count = 100
    lt.ep_dur_s_ema = 1.0
    lt.ep_surv_ema = 0.01
    lt.lane_ep_done_count[:] = torch.tensor([20, 20, 20, 20])
    lt.lane_ep_dur_ema[:] = torch.tensor([4.0, 4.0, 1.0, 1.0])
    lt.lane_ema[:] = torch.tensor([0.45, 0.45, 0.45, 0.45])
    lt.lane_level.zero_()
    _, _, _, _, _, lstats = lt.step(torch.zeros((512, V3_N_JOINTS), dtype=torch.float32))
    assert float(lt.lane_level[0].item()) > 0.0 and float(lt.lane_level[1].item()) > 0.0, (
        "Healthy lanes (dur>=2.5s) MUST advance independently even when global ep_dur/ep_surv is low!"
    )
    assert float(lt.lane_level[2].item()) == 0.0 and float(lt.lane_level[3].item()) == 0.0, (
        "Dying lanes (dur=1.0s < 2.5s) MUST remain gated at 0.0!"
    )
    for k in ("lane_dur0_mean", "lane_dur1_mean", "lane_dur2_mean", "lane_dur3_mean"):
        assert k in lstats
    snap_l = lt.snapshot()
    lt.lane_ep_dur_ema.zero_()
    lt.lane_ep_done_count.zero_()
    lt.restore(snap_l)
    assert float(lt.lane_ep_dur_ema[0].item()) > 2.5 and int(lt.lane_ep_done_count[0].item()) >= 20

    # 2. Run: -18.0 fail_penalty, RUN_LANE_PROBS=(0.35,0.25,0.20,0.20), dropped stepping_stones, com_h 0.16 on lanes 1..3,
    #    gentler lane_cap (0.40 + 0.45*lv), phantom v_kick age>=25 & lane_dur_gate fix!
    assert RUN_LANE_PROBS == (0.35, 0.25, 0.20, 0.20)
    assert "stepping_stones_beams" not in RUN_LANE_CATEGORIES[3]
    assert V3RunTaskConfig().fail_penalty == pytest.approx(RUN_FAIL_PENALTY)

    rw = _make_13tile_world(64)
    rt = V3RunTask(rw, V3RunTaskConfig(parallel_lanes=True, seed=17))
    assert rt.fail_penalty == pytest.approx(RUN_PARALLEL_FAIL_PENALTY)
    assert rt.fail_penalty == pytest.approx(-18.0)

    # Check com_h=0.18: Lane 0 terminates (0.20 threshold), Lane 1/2/3 survives (0.16 threshold)!
    rw2 = _make_13tile_world(4)
    rt2 = V3RunTask(rw2, V3RunTaskConfig(parallel_lanes=True, seed=17))
    rt2.env_lane_id[:] = torch.tensor([0, 1, 2, 3])
    rt2.env_cat_id[:] = torch.tensor(
        [
            rt2.active_categories.index("flat_micro"),
            rt2.active_categories.index("slopes_multi"),
            rt2.active_categories.index("curbs_dropoffs"),
            rt2.active_categories.index("gaps_trenches"),
        ]
    )
    rw2.qpos[:, 0] = rt2.cat_center_xy[rt2.env_cat_id, 0]
    rw2.qpos[:, 1] = rt2.cat_center_xy[rt2.env_cat_id, 1]
    rw2.qpos[:, 2] = FLOOR_Z_BASE + 0.18
    rw2.torso_com[:, :2] = rw2.qpos[:, :2]
    rw2.torso_com[:, 2] = FLOOR_Z_BASE + 0.18
    rw2.raw_height_scan[:] = -0.18  # floor_z = qpos_z + (-0.18) = FLOOR_Z_BASE -> com_h == 0.18 m
    rw2.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
    _, _, rew_c, done_c, _, _ = rt2.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_c[0]) is True and float(rew_c[0].item()) == pytest.approx(-18.0)
    assert bool(done_c[1]) is False and bool(done_c[2]) is False and bool(done_c[3]) is False

    # Check phantom v_kick fix: age < 25 envs with fast vx cannot inflate lane_ema[0]
    rt.lane_ema.zero_()
    rt.lane_level.zero_()
    rt.age[:] = 5  # < 25 ticks (0.10 s)
    rt.ema_vel_course[:, 0] = 0.45
    rt.inst_vel_course[:, 0] = 0.45
    rt.bucket[:] = 2
    rt.request[:, 0] = 0.45
    rw.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(64, 1, 1)
    rw.qpos[:, 2] = FLOOR_Z_BASE + 0.32
    rw.torso_com[:, 2] = FLOOR_Z_BASE + 0.32
    rw.raw_height_scan[:] = -0.32
    _, _, _, _, _, rstats = rt.step(torch.zeros((64, V3_N_JOINTS), dtype=torch.float32))
    assert float(rt.lane_ema[0].item()) == 0.0, "Ticks < 25 (v_kick launch window) must NEVER award lane0_flat credit!"
    for k in ("lane_dur0_mean", "lane_dur1_mean", "lane_dur2_mean", "lane_dur3_mean"):
        assert k in rstats

    # 3. Verify R3 warm-started Teacher->Student hparams & Colab CLI commands (Loco, Run, StandUp --resume)
    fake_w = tmp_path / "walk_v3_s15_best_resume.pt"
    fake_w.write_bytes(b"stub")
    lt_warm = loco_train.resolve_locomotion_hparams(
        loco_train.build_parser().parse_args(["--pipeline-stage", "oracle_teacher", "--init-weights", str(fake_w)])
    )
    assert lt_warm["init_std"] == pytest.approx(0.13) and lt_warm["min_std"] == pytest.approx(0.040) and lt_warm["max_std"] == pytest.approx(0.24)
    assert lt_warm["lr"] == pytest.approx(2.2e-4) and lt_warm["critic_warmup"] == 20
    assert lt_warm["entropy_coef_start"] == pytest.approx(0.0020) and lt_warm["entropy_coef_end"] == pytest.approx(0.0004)
    assert lt_warm["blind_dropout_prob"] == 0.0 and lt_warm["actor_scan_weight_decay"] == 0.0

    loco_in, loco_cmds = loco_colab.build_loco_colab_cmds(
        loco_colab.build_parser().parse_args(["--pipeline-stage", "teacher_student", "--init-weights", str(fake_w)])
    )
    assert loco_in["init_weights.pt"] == fake_w
    t_cmd_l = [c for c in loco_cmds if "--pipeline-stage oracle_teacher" in c][0]
    s_cmd_l = [c for c in loco_cmds if "--pipeline-stage student_dagger" in c][0]
    for tok in ("--init-weights /content/v3_in/init_weights.pt", "--critic-warmup 20", "--init-std 0.13", "--min-std 0.04", "--max-std 0.24", "--lr 0.00022", "--blind-dropout 0.0"):
        assert tok in t_cmd_l, f"Missing {tok} in Loco Teacher cmd: {t_cmd_l}"
    for tok in ("--dagger-coef-start 1.0", "--dagger-decay-updates 200", "--blind-dropout 0.15"):
        assert tok in s_cmd_l, f"Missing {tok} in Loco Student cmd: {s_cmd_l}"
    assert "--init-weights" not in s_cmd_l and "--critic-warmup" not in s_cmd_l

    rt_warm = run_train.resolve_run_train_hparams(
        run_train.build_parser().parse_args(["--pipeline-stage", "oracle_teacher", "--init-weights", str(fake_w)])
    )
    assert rt_warm["init_std"] == pytest.approx(0.13) and rt_warm["min_std"] == pytest.approx(0.040) and rt_warm["max_std"] == pytest.approx(0.24)
    assert rt_warm["lr"] == pytest.approx(2.2e-4) and rt_warm["critic_warmup"] == 20
    assert rt_warm["entropy_coef_start"] == pytest.approx(0.0020) and rt_warm["entropy_coef_end"] == pytest.approx(0.0004)
    assert rt_warm["blind_dropout_prob"] == 0.0 and rt_warm["actor_scan_weight_decay"] == 0.0

    run_in, run_cmds = run_colab.build_run_colab_cmds(
        run_colab.build_parser().parse_args(["--pipeline-stage", "teacher_student", "--init-weights", str(fake_w)])
    )
    assert run_in["init_weights.pt"] == fake_w
    t_cmd_r = [c for c in run_cmds if "--pipeline-stage oracle_teacher" in c][0]
    s_cmd_r = [c for c in run_cmds if "--pipeline-stage student_dagger" in c][0]
    for tok in ("--init-weights /content/v3_in/init_weights.pt", "--critic-warmup 20", "--init-std 0.13", "--min-std 0.04", "--max-std 0.24", "--lr 0.00022", "--blind-dropout 0.0"):
        assert tok in t_cmd_r, f"Missing {tok} in Run Teacher cmd: {t_cmd_r}"
    for tok in ("--dagger-coef-start 1.0", "--dagger-decay-updates 200", "--blind-dropout 0.15"):
        assert tok in s_cmd_r, f"Missing {tok} in Run Student cmd: {s_cmd_r}"
    assert "--init-weights" not in s_cmd_r and "--critic-warmup" not in s_cmd_r

    # StandUp colab_run --resume + optional --polish-updates chaining
    fake_res = tmp_path / "standup_resume.pt"
    fake_res.write_bytes(b"stub")
    su_in, su_cmds = su_colab.build_standup_colab_cmds(
        su_colab.build_parser().parse_args(
            [
                "--arch", "foothold_conv2d", "--dual-critic", "--fixture-variant", "r2",
                "--resume", str(fake_res), "--updates", "1400", "--polish-updates", "400",
                "--actor-scan-weight-decay", "0.0", "--blind-dropout", "0.15",
            ]
        )
    )
    assert su_in["resume.pt"] == fake_res
    su_joined = "\n".join(su_cmds)
    assert "--resume /content/v3_in/resume.pt" in su_joined
    assert "--stage polish --init-weights \"$TRAIN_CKPT\" --disable-pull" in su_joined
    assert "--updates 400" in su_joined


def test_v3_cross_arch_mlp_to_foothold_affine_parity_and_onnx(tmp_path: Path) -> None:
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        V3FootholdPerceptiveActor,
        current_v3_actor_std,
        load_v3_weights,
    )

    torch.manual_seed(173)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.28, knee_bend=0.18)

    # 1. Build host_v3_s11-shaped MLPModel actor + critic with non-trivial running normalizer & non-zero weights
    obs0 = _dummy_obs(batch=16, priv_dim=243, extero_valid=1.0, seed=173)
    cfg_src = V3PPOConfig(
        total_updates=1,
        horizon=4,
        device="cpu",
        skill="standup",
        arch="mlp",
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=0.04,
        min_std=0.015,
        max_std=0.28,
    )
    ppo_src = build_v3_ppo(None, cfg_src, obs0)
    for step_i in range(20):
        b = _dummy_obs(batch=32, priv_dim=243, extero_valid=1.0, seed=600 + step_i)
        # Mix standup and stand commands + non-zero mean/variance across proprio, cmd, extero_valid, scan
        b["actor"][:, :V3_PROPRIO_DIM] = b["actor"][:, :V3_PROPRIO_DIM] * 1.3 + 0.15
        standup_cmd = torch.from_numpy(make_v3_command(target_com_height=0.326, mode="standup"))
        stand_cmd = torch.from_numpy(make_v3_command(target_com_height=0.326, mode="stand"))
        b["actor"][:16, V3_COMMAND_SLICE] = standup_cmd
        b["actor"][16:, V3_COMMAND_SLICE] = stand_cmd
        b["actor"][:12, V3_EXTERO_VALID_SLICE] = 0.0
        b["actor"][:12, V3_HEIGHT_SCAN_SLICE] = 0.0
        b["actor"][12:, V3_EXTERO_VALID_SLICE] = 1.0
        b["actor"][12:, V3_HEIGHT_SCAN_SLICE] = -0.02 + 0.04 * torch.randn(20, V3_HEIGHT_SCAN_DIM)
        ppo_src.actor.update_normalization(b)
        ppo_src.critic.update_normalization(b)
    # Give MLP output layer realistic non-zero weights (build_v3_ppo zeroes tail) and small scan weights like host_v3_s11
    lin_layers = [m for m in ppo_src.actor.mlp.modules() if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        lin_layers[0].weight[:, V3_HEIGHT_SCAN_SLICE].mul_(0.02)
        lin_layers[-1].weight.normal_(0.0, 0.12)
        lin_layers[-1].bias.normal_(0.0, 0.05)

    ckpt_path = tmp_path / "host_v3_s11_like_best_resume.pt"
    torch.save({"ppo": ppo_src.save(), "update": 1400}, ckpt_path)

    # 2. Build fresh foothold_conv2d Dual-Critic PPO and warm-start via exact affine MLP -> Foothold conversion
    cfg_dst = V3PPOConfig(
        total_updates=1,
        horizon=4,
        device="cpu",
        skill="standup",
        arch="foothold_conv2d",
        use_dual_critic=True,
        dual_critic_reg_weight=0.20,
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=0.055,
        min_std=0.018,
        max_std=0.28,
    )
    ppo_dst = build_v3_ppo(None, cfg_dst, obs0)
    assert isinstance(ppo_dst.actor, V3FootholdPerceptiveActor)

    load_v3_weights(ppo_dst, ckpt_path, init_std=0.055)

    assert torch.allclose(ppo_dst.actor.obs_normalizer._mean, ppo_src.actor.obs_normalizer._mean[:, :V3_PROPRIO_DIM])
    assert torch.allclose(ppo_dst.critic.obs_normalizer._mean, ppo_src.critic.obs_normalizer._mean[:, :V3_PROPRIO_DIM])
    assert float(ppo_dst.actor.extero_proj.weight.norm().item()) > 0.1
    assert float(ppo_dst.actor.extero_proj.bias.abs().max().item()) == 0.0
    assert float(current_v3_actor_std(ppo_dst).mean().item()) == pytest.approx(0.055, abs=1e-5)

    # 3. Verify blind parity < 1e-4 rad and perceptive parity < 0.15 rad on standup/stand observations
    obs_probe = _dummy_obs(batch=16, priv_dim=243, extero_valid=1.0, seed=911)
    obs_probe["actor"][:8, V3_COMMAND_SLICE] = torch.from_numpy(make_v3_command(target_com_height=0.326, mode="standup"))
    obs_probe["actor"][8:, V3_COMMAND_SLICE] = torch.from_numpy(make_v3_command(target_com_height=0.326, mode="stand"))
    obs_blind = obs_probe.clone()
    obs_blind["actor"][:, V3_EXTERO_VALID_SLICE] = 0.0
    obs_blind["actor"][:, V3_HEIGHT_SCAN_SLICE] = 0.0
    obs_perc = obs_probe.clone()
    obs_perc["actor"][:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_perc["actor"][:, V3_HEIGHT_SCAN_SLICE] = -0.016

    ppo_src.actor.eval()
    ppo_dst.actor.eval()
    with torch.no_grad():
        raw_src_b = ppo_src.actor(obs_blind, stochastic_output=False)
        raw_dst_b = ppo_dst.actor(obs_blind, stochastic_output=False)
        tgt_src_b = action_map(raw_src_b, obs_blind["actor"])
        tgt_dst_b = action_map(raw_dst_b, obs_blind["actor"])
        blind_err_rad = float((tgt_dst_b - tgt_src_b).abs().max().item())

        raw_src_p = ppo_src.actor(obs_perc, stochastic_output=False)
        raw_dst_p = ppo_dst.actor(obs_perc, stochastic_output=False)
        tgt_src_p = action_map(raw_src_p, obs_perc["actor"])
        tgt_dst_p = action_map(raw_dst_p, obs_perc["actor"])
        perc_err_rad = float((tgt_dst_p - tgt_src_p).abs().max().item())

    assert float(raw_src_b.abs().max().item()) > 0.05, "Sanity: source MLP output must be non-trivial"
    assert blind_err_rad < 1e-4, f"MLP->Foothold blind parity error {blind_err_rad:.6f} rad exceeded 1e-4 rad"
    assert perc_err_rad < 0.15, f"MLP->Foothold perceptive delta {perc_err_rad:.4f} rad exceeded 0.15 rad"

    # 4. Visual branch gradient flow on perceptive obs + ONNX opset-17 export parity
    ppo_dst.actor.train()
    ppo_dst.actor.zero_grad(set_to_none=True)
    y_p = ppo_dst.actor(obs_perc, stochastic_output=False)
    y_p.pow(2).sum().backward()
    assert max(float(p.grad.abs().max().item()) for p in ppo_dst.actor.geo_stem.parameters() if p.grad is not None) > 1e-6
    assert max(float(p.grad.abs().max().item()) for p in ppo_dst.actor.near_branch.parameters() if p.grad is not None) > 1e-6
    assert max(float(p.grad.abs().max().item()) for p in ppo_dst.actor.far_branch.parameters() if p.grad is not None) > 1e-6

    onnx_path = tmp_path / "mlp_warm_foothold.onnx"
    receipt = export_v3_onnx(
        ppo_dst.actor,
        action_map,
        onnx_path,
        obs_perc["actor"],
        metadata={"arch": "foothold_conv2d"},
        receipt_path=tmp_path / "mlp_warm_foothold.json",
        atol=2e-5,
    )
    assert receipt["ort_parity_max_abs_rad"]["overall"] < 2e-5


def test_v3_r3_graded_tiles_apron_closure_student_autoinit_and_extero_gain(tmp_path: Path) -> None:
    import math
    from types import SimpleNamespace
    import mujoco
    from experiments.goose_v03_ppo.direct_locomotion import preserve_footprint, resting_center
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        V3FootholdPerceptiveActor,
        load_v3_weights,
        measure_onnx_extero_sensitivity,
    )
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.locomotion.task import (
        LOCO_KNEE_BEND,
        LOCO_PRIVILEGED_DIM,
        V3LocomotionTask,
    )
    from experiments.goose_v03_ppo.v3.run import train as run_train
    from experiments.goose_v03_ppo.v3.run.task import (
        RUN_PRIVILEGED_DIM,
        V3RunTask,
        V3RunTaskConfig,
    )
    from experiments.goose_v03_ppo.v3.terrain_arena import (
        FLOOR_Z_BASE,
        GAPS_GRADED_WIDTHS_M,
        GRADED_LANE_YS,
        SLOPES_GRADED_DEGS,
        STAIRS_GRADED_RISERS_M,
        V3_GRADED_TRAINING_TILES,
        V3_PARITY_TILES,
        V3_TERRAIN_CATEGORIES,
        V3_TERRAIN_FLOOR_GROUP,
        V3CPUTerrainWorld,
    )
    from experiments.goose_v03_ppo.v3.test_v3_locomotion import _FakeLocoWorld

    # Canonical benchmark & parity invariance
    assert len(V3_TERRAIN_CATEGORIES) == 12
    assert len(V3_PARITY_TILES) == 5
    for g in V3_GRADED_TRAINING_TILES:
        assert g not in V3_TERRAIN_CATEGORIES and g not in V3_PARITY_TILES

    # (a) Graded training tiles: mj_ray continuity + zero initial interpenetration across all 4 sub-lanes & light/heavy
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[V3_TERRAIN_FLOOR_GROUP] = 1
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gid = np.zeros(1, dtype=np.int32)

    def _ray_z(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float) -> float | None:
        dist = mujoco.mj_ray(model, data, np.array([x, y, 2.0], dtype=np.float64), down, geomgroup, 1, -1, gid)
        return None if dist < 0.0 else float(2.0 - dist)

    for tile_id in V3_GRADED_TRAINING_TILES:
        w_cpu = V3CPUTerrainWorld(mass="light", tile_id=tile_id, hot=False, arena=False, seed=17)
        m, d = w_cpu.model, w_cpu.data
        mujoco.mj_forward(m, d)
        if tile_id == "slopes_graded":
            for deg, ly in zip(SLOPES_GRADED_DEGS, GRADED_LANE_YS, strict=True):
                th = math.radians(deg)
                L = 1.40
                H = L * math.tan(th)
                for x in np.linspace(-0.40, 3.80, 43):
                    z = _ray_z(m, d, float(x), ly)
                    assert z is not None, f"Unexpected ray void on slopes_graded deg={deg} x={x}"
                    if x < 0.0 or x > 3.40:
                        exp_z = FLOOR_Z_BASE
                    elif x <= L:
                        exp_z = FLOOR_Z_BASE + x * math.tan(th)
                    elif x <= 2.00:
                        exp_z = FLOOR_Z_BASE + H
                    else:
                        exp_z = FLOOR_Z_BASE + (3.40 - x) * math.tan(th)
                    assert abs(z - exp_z) < 1e-4, f"slopes_graded deg={deg} x={x:.2f}: got {z:.5f}, exp {exp_z:.5f}"
        elif tile_id == "stairs_graded":
            for riser, ly in zip(STAIRS_GRADED_RISERS_M, GRADED_LANE_YS, strict=True):
                for step_i, sx in enumerate((-0.20, 0.17, 0.51, 0.85, 1.19, 1.53)):
                    z = _ray_z(m, d, sx, ly)
                    assert z is not None
                    assert abs(z - (FLOOR_Z_BASE + step_i * riser)) < 1e-4
        else:
            for gap_w, ly in zip(GAPS_GRADED_WIDTHS_M, GRADED_LANE_YS, strict=True):
                p1_end = gap_w + 0.55
                probes = [
                    (-0.20, True),
                    (0.5 * gap_w, False),
                    (gap_w + 0.25, True),
                    (p1_end + 0.5 * gap_w, False),
                    (p1_end + gap_w + 0.30, True),
                ]
                for px, expect_hit in probes:
                    assert (_ray_z(m, d, px, ly) is not None) == expect_hit

        # Zero initial interpenetration across all 4 sub-lanes + light & heavy (exact 1mm elastic foot seating, 0 obstacle pen)
        for mass in ("light", "heavy"):
            wm = V3CPUTerrainWorld(mass=mass, tile_id=tile_id, hot=False, arena=False, seed=17)
            c_q = resting_center(wm.spec, LOCO_KNEE_BEND)
            q_base = preserve_footprint(wm.spec, mass, c_q)
            for ly in GRADED_LANE_YS:
                q = q_base.copy()
                q[0], q[1], q[2] = -0.16, ly, FLOOR_Z_BASE + q_base[2]
                wm.data.qpos[:] = q
                wm.data.qvel[:] = 0.0
                mujoco.mj_forward(wm.model, wm.data)
                assert wm.data.ncon >= 8, f"{tile_id} {mass} ly={ly}: expected >=8 foot contacts, got {wm.data.ncon}"
                min_d = min(float(wm.data.contact[i].dist) for i in range(wm.data.ncon))
                assert min_d >= -0.0015, f"{tile_id} {mass} ly={ly}: interpenetration min_dist={min_d}"
                # +2 mm clearance spawn has strictly zero interpenetration (>= -1e-4) and clean 1-tick step
                q_clr = q.copy()
                q_clr[2] += 0.002
                wm.reset(tile_id=tile_id, qpos=q_clr, qvel=np.zeros(wm.model.nv))
                for ci in range(int(wm.data.ncon)):
                    assert float(wm.data.contact[ci].dist) >= -1e-4
                out1 = wm.step(c_q)
                assert float(out1["head_beak_force_n"]) < 1.0
                assert float(out1["self_penetration_min_m"]) >= -1e-4

    # (b) Flat-apron lane_ema closure (0.0 before lx>=0.18, >0 past obstacle lip), obstacle fail=-35, completion=+60,
    #     max_delta relaxation & knee extension near_stop exemption on obstacle_active
    all_cats_16 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES

    def _make_16tile_world(n: int = 32) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_16)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    lw = _make_16tile_world(32)
    lt = V3LocomotionTask(lw, parallel_lanes=True, seed=17)
    assert lt.observe()["privileged"].shape == (32, LOCO_PRIVILEGED_DIM)
    assert lt.obstacle_fail_penalty == pytest.approx(-35.0)
    assert lt.course_completed_bonus == pytest.approx(60.0)
    # Put all 32 envs on slopes_graded (Lane 1) on the flat entry apron (lx=-0.16 < +0.18) with clean forward tracking
    sg_id = lt.active_categories.index("slopes_graded")
    lt.env_cat_id[:] = sg_id
    lt.env_lane_id[:] = 1
    lt.in_stand[:] = False
    lt.cmd_vel[:, 0] = 0.40
    lt.cmd_vel[:, 1:] = 0.0
    lt.cmd_height_base[:] = 0.326
    lt.lane_target_yaw[:] = 0.0
    lt.lane_side_offset[:] = GRADED_LANE_YS[0]
    lt.age[:] = 30
    lt.seg_steps[:] = 30
    lt.step_ema[:] = 0.05
    lt.stately_step_ema[:] = 0.70
    lt.phase_lock_ema[:] = 0.70
    lt.filtered_vel[:, 0] = 0.40
    lt.filtered_vel[:, 1:] = 0.0
    cx = float(lt.cat_center_xy[sg_id, 0].item())
    lw.qpos[:, 0] = cx - 0.16
    lw.qpos[:, 1] = GRADED_LANE_YS[0]
    lw.qpos[:, 2] = FLOOR_Z_BASE + 0.326
    lw.qvel[:] = 0.0
    lw.qvel[:, 0] = 0.40
    lw.torso_com[:, 0] = cx - 0.16
    lw.torso_com[:, 1] = GRADED_LANE_YS[0]
    lw.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    lw.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(32, 1, 1)
    lw.raw_height_scan[:] = -0.326
    lt.prev_com.copy_(lw.torso_com)
    lt.prev_com[:, 0] -= 0.40 * 0.020
    lt.init_com_z[:] = FLOOR_Z_BASE + 0.326
    lt.prev_floor_z[:] = FLOOR_Z_BASE
    hist_k = torch.tensor([-(10 - k) for k in range(lt.com_xy_hist.shape[1])], dtype=torch.float32)
    lt.com_xy_hist[:, :, 0] = (cx - 0.16) + (hist_k * 0.40 * 0.020).unsqueeze(0)
    lt.com_xy_hist[:, :, 1] = GRADED_LANE_YS[0]
    lt.lane_ema.zero_()
    lt._refresh_command()
    _, _, _, _, _, st_apron = lt.step(torch.zeros((32, V3_N_JOINTS), dtype=torch.float32))
    assert float(st_apron["curr_stand_rate_mean"].mean().item()) > 0.5, "Sanity: track_ok must be True on flat apron"
    assert float(lt.lane_ema[1].item()) == 0.0, "Flat-apron (lx=-0.16 < +0.18) MUST award 0.0 lane_ema credit!"

    # Now advance onto the ramp (lx=+0.30 >= +0.18) -> lane_ema[1] MUST increase!
    lw.qpos[:, 0] = cx + 0.30
    lw.torso_com[:, 0] = cx + 0.30
    lt.prev_com.copy_(lw.torso_com)
    lt.prev_com[:, 0] -= 0.40 * 0.020
    lt.com_xy_hist[:, :, 0] = (cx + 0.30) + (hist_k * 0.40 * 0.020).unsqueeze(0)
    lt.step(torch.zeros((32, V3_N_JOINTS), dtype=torch.float32))
    assert float(lt.lane_ema[1].item()) > 0.0, "Engaged obstacle traversal (lx=+0.30) MUST award lane_ema credit!"

    # Verify obstacle fail penalty == -35.0 on Lane 1 vs -18.0 on Lane 0
    lw_f = _make_16tile_world(4)
    lt_f = V3LocomotionTask(lw_f, parallel_lanes=True, seed=17)
    lt_f.env_lane_id[:] = torch.tensor([0, 1, 2, 3])
    lw_f.torso_rot[:, 2, 2] = 0.30  # posture fall on all 4 lanes
    _, _, rew_f, done_f, _, _ = lt_f.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_f.all())
    assert float(rew_f[0].item()) == pytest.approx(-18.0)
    assert float(rew_f[1].item()) == pytest.approx(-35.0)
    assert float(rew_f[2].item()) == pytest.approx(-35.0)
    assert float(rew_f[3].item()) == pytest.approx(-35.0)

    # Verify max_delta hinge relaxation & knee extension near_stop exemption on obstacle_active vs flat
    lw_o = _make_16tile_world(4)
    lt_o = V3LocomotionTask(lw_o, parallel_lanes=True, seed=17)
    lt_o.env_cat_id[:] = lt_o.active_categories.index("flat_micro")
    lt_o.env_lane_id[:] = 0
    lt_o.in_stand[:] = False
    lt_o.cmd_vel[:, 0] = 0.40
    lw_o.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
    lw_o.qpos[:, 2] = FLOOR_Z_BASE + 0.326
    lw_o.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    # Put right knee j9 right at hard_lo (extension near 0.0) and delta=0.15 rad (triggers flat cliff, spared on obstacle!)
    lw_o.qpos[:, lt_o.qadr[9]] = lt_o.hard_lo[9] + 0.002
    snap_o = lt_o.snapshot()
    # Flat scan (obstacle_active=False): delta=0.15 hits 0.105/0.125/0.145 cliff + near_stop on j9
    lw_o.raw_height_scan[:] = -0.326
    lt_o.last_target.copy_(lt_o.center.unsqueeze(0).expand(4, -1))
    lt_o.last_target[:, 9] -= 0.15
    _, _, rew_flat_wall, _, _, _ = lt_o.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    # Obstacle scan (+8 cm riser ahead -> obstacle_active=True): delta=0.15 spared from 0.16/0.20/0.24 & j9 near_stop exempt!
    lt_o.restore(snap_o)
    g_step = torch.full((4, 17, 11), -0.326, dtype=torch.float32)
    g_step[:, 7:, :] = -0.246  # +8 cm step ahead -> ahead_step=0.08 > 0.03 -> obstacle_active=True
    lw_o.raw_height_scan[:] = g_step.reshape(4, -1)
    lt_o.last_target.copy_(lt_o.center.unsqueeze(0).expand(4, -1))
    lt_o.last_target[:, 9] -= 0.15
    _, _, rew_obs_free, _, _, _ = lt_o.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert float(rew_obs_free.mean().item()) > float(rew_flat_wall.mean().item()) + 2.0

    # Verify Run flat-apron lane_ema closure & frozen 229-D priv
    rw = _make_16tile_world(32)
    rt = V3RunTask(rw, V3RunTaskConfig(parallel_lanes=True, seed=17))
    assert rt.observe()["privileged"].shape == (32, RUN_PRIVILEGED_DIM)
    assert rt.obstacle_fail_penalty == pytest.approx(-35.0)
    assert rt.course_completed_bonus == pytest.approx(60.0)
    sg_r = rt.active_categories.index("slopes_graded")
    rt.env_cat_id[:] = sg_r
    rt.env_lane_id[:] = 1
    rt.age[:] = 40
    rt.bucket[:] = 2
    rt.request[:, 0] = 0.50
    rt.ema_vel_course[:, 0] = 0.50
    rt.inst_vel_course[:, 0] = 0.50
    cx_r = float(rt.cat_center_xy[sg_r, 0].item())
    rw.qpos[:, 0] = cx_r - 0.16
    rw.qpos[:, 1] = GRADED_LANE_YS[0]
    rw.qpos[:, 2] = FLOOR_Z_BASE + 0.326
    rw.torso_com[:, 0] = cx_r - 0.16
    rw.torso_com[:, 1] = GRADED_LANE_YS[0]
    rw.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
    rw.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(32, 1, 1)
    rw.raw_height_scan[:] = -0.326
    rt.prev_com.copy_(rw.torso_com)
    rt.prev_com[:, 0] -= 0.50 * 0.020
    rt.init_com_z[:] = FLOOR_Z_BASE + 0.326
    rt.prev_floor_z[:] = FLOOR_Z_BASE
    rt.lane_ema.zero_()
    rt.step(torch.zeros((32, V3_N_JOINTS), dtype=torch.float32))
    assert float(rt.lane_ema[1].item()) == 0.0, "Run flat-apron (lx=-0.16 < +0.18) MUST award 0.0 lane_ema credit!"
    rw.qpos[:, 0] = cx_r + 0.30
    rw.torso_com[:, 0] = cx_r + 0.30
    rt.prev_com.copy_(rw.torso_com)
    rt.prev_com[:, 0] -= 0.50 * 0.020
    rt.step(torch.zeros((32, V3_N_JOINTS), dtype=torch.float32))
    assert float(rt.lane_ema[1].item()) > 0.0, "Run engaged obstacle traversal (lx=+0.30) MUST award lane_ema credit!"

    # (c) student_dagger auto-initializes from teacher_ckpt when --init-weights omitted (both Loco & Run)
    fake_t = tmp_path / "teacher_best_resume.pt"
    fake_t.write_bytes(b"stub")
    for mod, fn_name in ((loco_train, "resolve_locomotion_hparams"), (run_train, "resolve_run_train_hparams")):
        hp_s = getattr(mod, fn_name)(
            mod.build_parser().parse_args(["--pipeline-stage", "student_dagger", "--teacher-ckpt", str(fake_t)])
        )
        assert hp_s["effective_init_weights"] == fake_t
        assert hp_s["critic_warmup"] == 20
        assert hp_s["init_std"] == pytest.approx(0.055)
        assert hp_s["lr"] == pytest.approx(1.2e-4)
        assert hp_s["dagger_coef_start"] == pytest.approx(1.0)
        assert hp_s["dagger_decay_updates"] == 200

    # (d) extero_proj_gain=0.30 ONNX opset-17 parity < 2e-5 rad
    torch.manual_seed(211)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.35, knee_bend=0.18)
    obs0 = _dummy_obs(batch=16, priv_dim=230, extero_valid=1.0, seed=211)
    ppo_src = build_v3_ppo(
        None,
        V3PPOConfig(total_updates=1, horizon=4, device="cpu", arch="perceptive_conv2d", hidden_dims=(512, 384, 256)),
        obs0,
    )
    tail_src = [m for m in ppo_src.actor.mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        tail_src.weight.normal_(0.0, 0.12)
        tail_src.bias.normal_(0.0, 0.05)
    ckpt_src = tmp_path / "s15_src.pt"
    torch.save({"ppo": ppo_src.save(), "update": 1200}, ckpt_src)

    ppo_fh = build_v3_ppo(
        None,
        V3PPOConfig(total_updates=1, horizon=4, device="cpu", arch="foothold_conv2d", hidden_dims=(512, 384, 256)),
        obs0,
    )
    assert isinstance(ppo_fh.actor, V3FootholdPerceptiveActor)
    load_v3_weights(ppo_fh, ckpt_src, init_std=0.13, extero_proj_gain=0.30)
    onnx_p = tmp_path / "r3_gain030_foothold.onnx"
    rec = export_v3_onnx(
        ppo_fh.actor,
        action_map,
        onnx_p,
        obs0["actor"],
        metadata={"arch": "foothold_conv2d", "extero_proj_gain": 0.30},
        receipt_path=tmp_path / "r3_gain030_foothold.json",
        atol=2e-5,
    )
    assert rec["ort_parity_max_abs_rad"]["overall"] < 2e-5
    sens = measure_onnx_extero_sensitivity(onnx_p, mode="locomotion", vx=0.45)
    assert sens["blind_diff_max_deg"] < 1e-4
    assert sens["stair12cm_max_deg"] > 0.05


def test_v3_r3b_zero_void_graded_tiles_sublane_mix_run_stair_and_foothold_warmstart(tmp_path: Path) -> None:
    import math
    from types import SimpleNamespace
    import mujoco
    from experiments.goose_v03_ppo.direct_locomotion import preserve_footprint, resting_center
    from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
        V3FootholdPerceptiveActor,
        current_v3_actor_std,
        load_v3_weights,
    )
    from experiments.goose_v03_ppo.v3.locomotion.task import (
        LOCO_KNEE_BEND,
        V3LocomotionTask,
        _graded_sublane_probs,
    )
    from experiments.goose_v03_ppo.v3.run.task import V3RunTask, V3RunTaskConfig
    from experiments.goose_v03_ppo.v3.terrain_arena import (
        FLOOR_Z_BASE,
        GAPS_GRADED_WIDTHS_M,
        GRADED_LANE_YS,
        SLOPES_GRADED_DEGS,
        STAIRS_GRADED_RISERS_M,
        V3_GRADED_TRAINING_TILES,
        V3_TERRAIN_CATEGORIES,
        V3_TERRAIN_FLOOR_GROUP,
        V3CPUTerrainWorld,
    )
    from experiments.goose_v03_ppo.v3.test_v3_locomotion import _FakeLocoWorld

    # 1. Zero-void height scans across all 4 sub-lanes on slopes_graded & stairs_graded,
    #    and zero border/apron voids on gaps_graded outside the real frontal trenches [0,w] and [0.55+w, 0.55+2w].
    geomgroup = np.zeros(6, dtype=np.uint8)
    geomgroup[V3_TERRAIN_FLOOR_GROUP] = 1
    down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    gid = np.zeros(1, dtype=np.int32)

    def _ray_z(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float) -> float | None:
        dist = mujoco.mj_ray(model, data, np.array([x, y, 2.0], dtype=np.float64), down, geomgroup, 1, -1, gid)
        return None if dist < 0.0 else float(2.0 - dist)

    # slopes_graded: 0.000000 mm seam discontinuity AND 0/187 void cells across all 4 lanes at lx in (-0.35,-0.18,+0.50,+1.40)
    w_sl = V3CPUTerrainWorld(mass="light", tile_id="slopes_graded", hot=False, arena=False, seed=17)
    q_base = preserve_footprint(w_sl.spec, "light", resting_center(w_sl.spec, LOCO_KNEE_BEND))
    for deg, ly in zip(SLOPES_GRADED_DEGS, GRADED_LANE_YS, strict=True):
        th = math.radians(deg)
        L = 1.40
        H = L * math.tan(th)
        for lx in (-0.35, -0.18, 0.50, 1.40):
            surf_z = FLOOR_Z_BASE if lx < 0.0 else (FLOOR_Z_BASE + min(lx, L) * math.tan(th))
            q = q_base.copy()
            q[0], q[1], q[2] = lx, ly, surf_z + float(q_base[2])
            q[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            w_sl.reset(tile_id="slopes_graded", qpos=q, qvel=np.zeros(w_sl.model.nv))
            scan = w_sl.query_height_scan(extero_valid=1.0)
            n_void = int((scan <= -0.90).sum())
            assert n_void == 0, f"slopes_graded deg={deg} ly={ly} lx={lx}: expected 0/187 voids, got {n_void}"
        for sx in (0.0, 1.40, 2.00, 3.40):
            z = _ray_z(w_sl.model, w_sl.data, sx, ly)
            exp_z = FLOOR_Z_BASE if sx in (0.0, 3.40) else (FLOOR_Z_BASE + H)
            assert z is not None and abs(z - exp_z) < 1e-6

    # stairs_graded: 0/187 void cells across all 4 lanes at lx in (-0.35,-0.18,+0.50,+1.00)
    w_st = V3CPUTerrainWorld(mass="light", tile_id="stairs_graded", hot=False, arena=False, seed=17)
    for riser, ly in zip(STAIRS_GRADED_RISERS_M, GRADED_LANE_YS, strict=True):
        for lx in (-0.35, -0.18, 0.50, 1.00):
            step_i = 0 if lx < 0.0 else min(5, int(lx / 0.34) + 1)
            q = q_base.copy()
            q[0], q[1], q[2] = lx, ly, FLOOR_Z_BASE + step_i * riser + float(q_base[2])
            q[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            w_st.reset(tile_id="stairs_graded", qpos=q, qvel=np.zeros(w_st.model.nv))
            scan = w_st.query_height_scan(extero_valid=1.0)
            n_void = int((scan <= -0.90).sum())
            assert n_void == 0, f"stairs_graded riser={riser} ly={ly} lx={lx}: expected 0/187 voids, got {n_void}"

    # gaps_graded: 0 voids on entry apron (row 0 / x < 0) and outer columns outside the real frontal trenches!
    w_gp = V3CPUTerrainWorld(mass="light", tile_id="gaps_graded", hot=False, arena=False, seed=17)
    xs_grid = np.array([-0.40 + 0.10 * i for i in range(17)], dtype=np.float64)
    for gw, ly in zip(GAPS_GRADED_WIDTHS_M, GRADED_LANE_YS, strict=True):
        for lx in (-0.35, -0.18):
            q = q_base.copy()
            q[0], q[1], q[2] = lx, ly, FLOOR_Z_BASE + float(q_base[2])
            q[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            w_gp.reset(tile_id="gaps_graded", qpos=q, qvel=np.zeros(w_gp.model.nv))
            grid = w_gp.query_height_scan(extero_valid=1.0).reshape(17, 11)
            # Entry apron rows (world x < 0.0) MUST have strictly 0 voids across all 11 columns!
            world_xs = lx + xs_grid
            apron_rows = world_xs < -1e-4
            assert int((grid[apron_rows, :] <= -0.90).sum()) == 0
            # Outside trenches ([0, gw] and [0.55+gw, 0.55+2*gw]), outer columns 0 and 10 MUST have strictly 0 voids!
            in_trench = ((world_xs >= -1e-4) & (world_xs <= gw + 1e-4)) | (
                (world_xs >= 0.55 + gw - 1e-4) & (world_xs <= 0.55 + 2.0 * gw + 1e-4)
            )
            solid_rows = ~in_trench
            assert int((grid[solid_rows, 0] <= -0.90).sum()) == 0
            assert int((grid[solid_rows, 10] <= -0.90).sum()) == 0
            # And real frontal trenches MUST still produce real void cells!
            assert int((grid[in_trench, :] <= -0.90).sum()) > 0

    # 2. Graded sub-lane mix at lv=0 == (0.70, 0.25, 0.05, 0.00) & smooth progression
    p0 = _graded_sublane_probs(0.0)
    assert p0 == pytest.approx((0.70, 0.25, 0.05, 0.00))
    assert sum(_graded_sublane_probs(0.5)) == pytest.approx(1.0)
    assert _graded_sublane_probs(1.0) == pytest.approx((0.10, 0.15, 0.30, 0.45))

    # 3. Loco parallel_lanes track_ok relaxation (inst_vel=0.35, yaw_err=0.50 passes parallel_lanes, fails legacy)
    all_cats_16 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES

    def _make_16tile_world(n: int = 8) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_16)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    for par_flag, expect_pass in ((False, False), (True, True)):
        lw = _make_16tile_world(8)
        lt = V3LocomotionTask(lw, parallel_lanes=par_flag, seed=17)
        fm_id = lt.active_categories.index("flat_micro")
        lt.env_cat_id[:] = fm_id
        lt.env_lane_id[:] = 0
        lt.in_stand[:] = False
        lt.cmd_vel[:, 0] = 0.40
        lt.cmd_vel[:, 1:] = 0.0
        lt.cmd_height_base[:] = 0.326
        lt.age[:] = 30
        lt.seg_steps[:] = 30
        lt.step_ema[:] = 0.05
        lt.stately_step_ema[:] = 0.70
        lt.phase_lock_ema[:] = 0.70
        lt.filtered_vel[:, 0] = 0.40
        lt.filtered_vel[:, 1] = 0.0
        lt.filtered_vel[:, 2] = 0.50  # yaw_err=0.50: > 0.45 legacy, < 0.55 parallel_lanes!
        cx = float(lt.cat_center_xy[fm_id, 0].item())
        lw.qpos[:, 0] = cx
        lw.qpos[:, 1] = 0.0
        lw.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        lw.qvel[:] = 0.0
        lw.qvel[:, 0] = 0.75  # inst_vel_rmse=0.35: > 0.30 legacy, < 0.40 parallel_lanes!
        lw.qvel[:, 5] = 0.50
        lw.torso_com[:, 0] = cx
        lw.torso_com[:, 1] = 0.0
        lw.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        lw.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(8, 1, 1)
        lw.raw_height_scan[:] = -0.326
        lt.prev_com.copy_(lw.torso_com)
        lt.prev_com[:, 0] -= 0.40 * 0.020
        hist_k = torch.tensor([-(10 - k) for k in range(lt.com_xy_hist.shape[1])], dtype=torch.float32)
        lt.com_xy_hist[:, :, 0] = cx + (hist_k * 0.40 * 0.020).unsqueeze(0)
        lt.com_xy_hist[:, :, 1] = 0.0
        lt._refresh_command()
        _, _, _, _, _, st_t = lt.step(torch.zeros((8, V3_N_JOINTS), dtype=torch.float32))
        ok_rate = float(st_t["curr_stand_rate_mean"].mean().item())
        assert (ok_rate > 0.5) == expect_pass, f"parallel_lanes={par_flag}: ok_rate={ok_rate}, expect_pass={expect_pass}"

    # 4. Run stair forward-pitch cap (> +14 deg penalized vs +6 deg when ahead_step > 0.03) & Lane 2 vx cap >= 0.72
    rw = _make_16tile_world(8)
    rt = V3RunTask(rw, V3RunTaskConfig(parallel_lanes=True, seed=17))
    rt.lane_level.zero_()
    rt.env_lane_id[:] = 2
    rt.env_cat_id[:] = rt.active_categories.index("stairs_graded")
    rt.episode_mode[:] = 2  # sustained run
    rt.progress = 1.0  # samples 0.70-1.00 m/s
    rt._configure_segment(torch.arange(8), stage=0)
    assert float(rt.request[:, 0].max().item()) >= 0.699 and float(rt.request[:, 0].max().item()) <= 0.721

    def _run_stair_pitch_probe(pitch_deg: float) -> float:
        rw_p = _make_16tile_world(4)
        rt_p = V3RunTask(rw_p, V3RunTaskConfig(parallel_lanes=True, seed=17))
        rt_p.env_lane_id[:] = 2
        rt_p.env_cat_id[:] = rt_p.active_categories.index("stairs_graded")
        rt_p.bucket[:] = 2
        rt_p.request[:, 0] = 0.65
        rt_p.ema_vel_course[:, 0] = 0.65
        rt_p.inst_vel_course[:, 0] = 0.65
        th = math.radians(pitch_deg)
        c, s = math.cos(th), math.sin(th)
        # Ry(+th): torso_rot[2,0] = -sin(th), torso_rot[2,2] = cos(th) -> atan2(-R[2,0], R[2,2]) = +th!
        rot = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float32)
        rw_p.torso_rot[:] = rot.unsqueeze(0).repeat(4, 1, 1)
        cx_s = float(rt_p.cat_center_xy[rt_p.env_cat_id[0], 0].item())
        rw_p.qpos[:, 0] = cx_s
        rw_p.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        rw_p.torso_com[:, 0] = cx_s
        rw_p.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        rt_p.prev_com.copy_(rw_p.torso_com)
        rt_p.prev_com[:, 0] -= 0.65 * 0.020
        g_st = torch.full((4, 17, 11), -0.326, dtype=torch.float32)
        g_st[:, 6:, :] = -0.246  # +8 cm stair ahead -> ahead_step = 0.08 > 0.03
        rw_p.raw_height_scan[:] = g_st.reshape(4, -1)
        _, _, rew_p, _, _, _ = rt_p.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(rew_p.mean().item())

    assert _run_stair_pitch_probe(6.0) > _run_stair_pitch_probe(24.0) + 0.50

    # 5. Same-arch V3FootholdPerceptiveActor -> V3FootholdPerceptiveActor --init-weights preserves ALL weights (incl. extero_proj)
    #    while resetting log_std -> init_std and leaving optimizer & lane_level fresh!
    torch.manual_seed(313)
    obs0 = _dummy_obs(batch=16, priv_dim=230, extero_valid=1.0, seed=313)
    ppo_t = build_v3_ppo(
        None,
        V3PPOConfig(total_updates=1, horizon=4, device="cpu", arch="foothold_conv2d", hidden_dims=(512, 384, 256), init_std=0.07),
        obs0,
    )
    assert isinstance(ppo_t.actor, V3FootholdPerceptiveActor)
    with torch.no_grad():
        ppo_t.actor.extero_proj.weight.normal_(0.0, 0.25)
        ppo_t.actor.extero_proj.bias.normal_(0.0, 0.05)
        ppo_t.actor.geo_stem[0].weight.normal_(0.0, 0.20)
        for p in ppo_t.actor.mlp.parameters():
            p.normal_(0.0, 0.10)
    ppo_t.actor.update_normalization(obs0)
    ckpt_fh = tmp_path / "foothold_r3_teacher_resume.pt"
    torch.save({"ppo": ppo_t.save(), "update": 400, "task": {"lane_level": torch.tensor([0.5, 0.5, 0.5, 0.5])}}, ckpt_fh)

    ppo_next = build_v3_ppo(
        None,
        V3PPOConfig(total_updates=1, horizon=4, device="cpu", arch="foothold_conv2d", hidden_dims=(512, 384, 256), init_std=0.12),
        obs0,
    )
    load_v3_weights(ppo_next, ckpt_fh, init_std=0.12)
    assert torch.allclose(ppo_next.actor.extero_proj.weight, ppo_t.actor.extero_proj.weight)
    assert torch.allclose(ppo_next.actor.extero_proj.bias, ppo_t.actor.extero_proj.bias)
    assert torch.allclose(ppo_next.actor.geo_stem[0].weight, ppo_t.actor.geo_stem[0].weight)
    assert torch.allclose(ppo_next.actor.near_branch[3].weight, ppo_t.actor.near_branch[3].weight)
    assert torch.allclose(ppo_next.actor.far_branch[4].weight, ppo_t.actor.far_branch[4].weight)
    assert torch.allclose(ppo_next.actor.proprio_cmd_encoder[0].weight, ppo_t.actor.proprio_cmd_encoder[0].weight)
    assert torch.allclose(ppo_next.actor.obs_normalizer._mean, ppo_t.actor.obs_normalizer._mean)
    assert float(current_v3_actor_std(ppo_next).mean().item()) == pytest.approx(0.12, abs=1e-5)
    assert len(ppo_next.optimizer.state) == 0


def test_v3_r3c_jolt_polish_patch(tmp_path: Path) -> None:
    import math
    from types import SimpleNamespace
    import mujoco
    from experiments.goose_v03_ppo.direct_locomotion import preserve_footprint, resting_center
    from experiments.goose_v03_ppo.v3.locomotion import train as loco_train
    from experiments.goose_v03_ppo.v3.locomotion.task import (
        LOCO_KNEE_BEND,
        TILE_SAFE_BOUNDS,
        V3LocomotionTask,
    )
    from experiments.goose_v03_ppo.v3.run import train as run_train
    from experiments.goose_v03_ppo.v3.run.task import (
        RUN_BRAKE_POLISH_LANE_PROBS,
        RUN_LANE_PROBS,
        V3RunTask,
        V3RunTaskConfig,
    )
    from experiments.goose_v03_ppo.v3.standup import train as su_train
    from experiments.goose_v03_ppo.v3.standup.task import V3HostStandupTask
    from experiments.goose_v03_ppo.v3.terrain_arena import (
        FLOOR_Z_BASE,
        GAPS_GRADED_WIDTHS_M,
        GRADED_LANE_YS,
        STAIRS_GRADED_RISERS_M,
        V3_GRADED_TRAINING_TILES,
        V3_TERRAIN_CATEGORIES,
        V3CPUTerrainWorld,
    )
    from experiments.goose_v03_ppo.v3.test_v3_locomotion import _FakeLocoWorld

    def _ray_z(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float) -> float | None:
        geomgroup = np.zeros(6, dtype=np.uint8)
        geomgroup[1] = 1
        geomid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(
            model,
            data,
            np.array([x, y, 5.0], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            geomgroup,
            1,
            -1,
            geomid,
        )
        return None if dist < 0.0 else float(5.0 - dist)

    # 1. stairs_graded: symmetric 5-step ascent + 1.20 m top landing + 5-step descent + 1.20 m exit pad -> 0/187 voids everywhere!
    w_st = V3CPUTerrainWorld(mass="light", tile_id="stairs_graded", hot=False, arena=False, seed=17)
    q_base = preserve_footprint(w_st.spec, "light", resting_center(w_st.spec, LOCO_KNEE_BEND))
    tread = 0.34
    d_start = 5.0 * tread + 1.20  # 2.90 m
    for riser, ly in zip(STAIRS_GRADED_RISERS_M, GRADED_LANE_YS, strict=True):
        # Verify exact heights on top landing, all 5 descending steps (4, 3, 2, 1, 0 * riser), and exit pad
        z_top = _ray_z(w_st.model, w_st.data, 2.30, ly)
        assert z_top is not None and abs(z_top - (FLOOR_Z_BASE + 5.0 * riser)) < 1e-6
        for k in range(5):
            zd = _ray_z(w_st.model, w_st.data, d_start + tread * (k + 0.5), ly)
            assert zd is not None and abs(zd - (FLOOR_Z_BASE + (4 - k) * riser)) < 1e-6
        z_exit = _ray_z(w_st.model, w_st.data, d_start + 5.0 * tread + 0.60, ly)
        assert z_exit is not None and abs(z_exit - FLOOR_Z_BASE) < 1e-6

        # Verify 0/187 void cells across ascent, top landing, descent, and exit completion bound!
        for lx in (-0.35, -0.18, 0.50, 1.00, 2.30, 3.10, 3.80, 4.50):
            if lx < 0.0:
                surf_z = FLOOR_Z_BASE
            elif lx < 5.0 * tread:
                surf_z = FLOOR_Z_BASE + (int(lx / tread) + 1) * riser
            elif lx < d_start:
                surf_z = FLOOR_Z_BASE + 5.0 * riser
            elif lx < d_start + 5.0 * tread:
                surf_z = FLOOR_Z_BASE + max(0, 4 - int((lx - d_start) / tread)) * riser
            else:
                surf_z = FLOOR_Z_BASE
            q = q_base.copy()
            q[0], q[1], q[2] = lx, ly, surf_z + float(q_base[2])
            q[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            w_st.reset(tile_id="stairs_graded", qpos=q, qvel=np.zeros(w_st.model.nv))
            scan = w_st.query_height_scan(extero_valid=1.0)
            n_void = int((scan <= -0.90).sum())
            assert n_void == 0, f"stairs_graded riser={riser} ly={ly} lx={lx}: expected 0/187 voids, got {n_void}"
    assert TILE_SAFE_BOUNDS["stairs_graded"][1] == pytest.approx(4.55)

    # 2. gaps_graded: extended [-1.50, 0.00] apron -> at lx=-0.95 long-approach, 0 rear/border voids outside real frontal trenches!
    w_gp = V3CPUTerrainWorld(mass="light", tile_id="gaps_graded", hot=False, arena=False, seed=17)
    xs_grid = np.array([-0.40 + 0.10 * i for i in range(17)], dtype=np.float64)
    for gw, ly in zip(GAPS_GRADED_WIDTHS_M, GRADED_LANE_YS, strict=True):
        q = q_base.copy()
        q[0], q[1], q[2] = -0.95, ly, FLOOR_Z_BASE + float(q_base[2])
        q[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        w_gp.reset(tile_id="gaps_graded", qpos=q, qvel=np.zeros(w_gp.model.nv))
        grid = w_gp.query_height_scan(extero_valid=1.0).reshape(17, 11)
        world_xs = -0.95 + xs_grid
        apron_rows = world_xs < -1e-4
        assert int((grid[apron_rows, :] <= -0.90).sum()) == 0, f"gaps_graded gw={gw} ly={ly} lx=-0.95 had rear apron voids!"
        in_trench = ((world_xs >= -1e-4) & (world_xs <= gw + 1e-4)) | (
            (world_xs >= 0.55 + gw - 1e-4) & (world_xs <= 0.55 + 2.0 * gw + 1e-4)
        )
        solid_rows = ~in_trench
        assert int((grid[solid_rows, :] <= -0.90).sum()) == 0, f"gaps_graded gw={gw} ly={ly} lx=-0.95 had border voids!"
        assert int((grid[in_trench, :] <= -0.90).sum()) > 0
    assert TILE_SAFE_BOUNDS["gaps_graded"][0] <= -1.10

    # 3. Locomotion R3c: --init-lane-levels, long+close gap spawns, 30% shallow-trench depth DR (blind-safe), crisp slope vx
    l_args = loco_train.build_parser().parse_args(["--init-lane-levels", "0.50,0.70,0.65,0.60", "--arch", "foothold_conv2d"])
    l_hp = loco_train.resolve_locomotion_hparams(l_args)
    assert l_hp["init_lane_levels"] == pytest.approx((0.50, 0.70, 0.65, 0.60))

    all_cats_16 = V3_TERRAIN_CATEGORIES + ("open_rough_flat",) + V3_GRADED_TRAINING_TILES

    def _make_16tile_world(n: int = 256) -> _FakeLocoWorld:
        w = _FakeLocoWorld(num_envs=n)
        tiles = [SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(all_cats_16)]
        w.layout = SimpleNamespace(tiles=tiles, tile_by_id={t.tile_id: t for t in tiles})
        w.env_corner_id = torch.zeros(n, dtype=torch.long)
        return w

    lw = _make_16tile_world(512)
    lt = V3LocomotionTask(lw, parallel_lanes=True, init_lane_levels=(0.50, 0.70, 0.65, 0.60), seed=17)
    assert torch.allclose(lt.lane_level, torch.tensor([0.50, 0.70, 0.65, 0.60]))
    assert lt.curr_level == pytest.approx(0.6125)
    # Check gaps_graded spawn spread (long-approach <= -0.42 AND close >= -0.38)
    gg_mask = lt.env_cat_id == lt.gaps_graded_cat_idx
    assert int(gg_mask.sum().item()) > 10
    gg_lx = lw.qpos[gg_mask, 0] - lt.cat_center_xy[lt.gaps_graded_cat_idx, 0]
    assert int((gg_lx <= -0.42).sum().item()) > 0 and int((gg_lx >= -0.38).sum().item()) > 0
    assert float(gg_lx.min().item()) >= -1.00
    # Check shallow-trench depth DR clamps <-0.85 voids to [-0.65, -0.40] while preserving strict blind zeroing!
    lt.shallow_gap_depth[:] = -0.50
    test_scan = torch.full((512, 187), -0.32, dtype=torch.float32)
    test_scan[:, 100:115] = -1.00
    ev = torch.ones((512, 1), dtype=torch.float32)
    ev[:32, 0] = 0.0
    test_scan[:32, :] = 0.0
    out_scan = lt._apply_shallow_gap_dr(test_scan, ev)
    assert float(out_scan[:32].abs().max().item()) == 0.0, "Blind envs MUST remain strictly 0.0 under shallow-gap DR!"
    assert torch.allclose(out_scan[32:, 100:115], torch.full((480, 15), -0.50))
    assert torch.allclose(out_scan[32:, :100], torch.full((480, 100), -0.32))
    # Verify nominal slope vx is centered around ~0.445 m/s at lv1=0.70
    sl_mask = (lt.env_cat_id == lt.slopes_graded_cat_idx) & (~lt.in_stand)
    if int(sl_mask.sum().item()) >= 10:
        sl_vx_mean = float(lt.cmd_vel[sl_mask, 0].mean().item())
        assert 0.40 <= sl_vx_mean <= 0.50, f"Slope nominal vx mean should be ~0.445 m/s, got {sl_vx_mean:.3f}"
    _, _, _, _, _, _ = lt.step(torch.zeros((512, V3_N_JOINTS), dtype=torch.float32))

    # 4. Run R3c: --init-lane-levels & --brake-polish (45% Lane 0, ~75% sprint->STOP_BRAKE, +8.0 settle bonus, -30.0 brake fall)
    r_args = run_train.build_parser().parse_args([
        "--init-lane-levels", "1.00,0.85,0.70,0.85",
        "--brake-polish",
        "--init-std", "0.060",
        "--min-std", "0.030",
        "--arch", "foothold_conv2d",
    ])
    r_hp = run_train.resolve_run_train_hparams(r_args)
    assert r_hp["init_lane_levels"] == pytest.approx((1.00, 0.85, 0.70, 0.85))
    assert r_hp["brake_polish"] is True
    assert float(r_hp["init_std"]) == pytest.approx(0.060)
    assert float(r_hp["max_std"]) >= 0.14

    rw = _make_16tile_world(512)
    rt_bp = V3RunTask(
        rw,
        V3RunTaskConfig(
            parallel_lanes=True,
            init_lane_levels=(1.00, 0.85, 0.70, 0.85),
            brake_polish=True,
            seed=17,
        ),
    )
    assert torch.allclose(rt_bp.lane_level, torch.tensor([1.00, 0.85, 0.70, 0.85]))
    p_bp = rt_bp._run_category_sampling_probs()
    l0_prob_bp = float(p_bp[rt_bp.cat_to_lane == 0].sum().item())
    assert l0_prob_bp == pytest.approx(RUN_BRAKE_POLISH_LANE_PROBS[0], abs=1e-4)
    l0_envs = rt_bp.env_lane_id == 0
    l0_sprint_brake_frac = float(((rt_bp.episode_mode[l0_envs] == 0) | (rt_bp.episode_mode[l0_envs] == 3)).float().mean().item())
    assert 0.62 <= l0_sprint_brake_frac <= 0.88, f"Expected ~75% Lane 0 sprint->STOP_BRAKE, got {l0_sprint_brake_frac:.3f}"
    _, _, _, _, _, _ = rt_bp.step(torch.zeros((512, V3_N_JOINTS), dtype=torch.float32))

    # Verify brake-fall penalty == -30.0 (vs -18.0 when brake_polish=False) and settled bonus ~+8.0
    for bp_flag, expected_fall_pen in ((False, -18.0), (True, -30.0)):
        rw_f = _make_16tile_world(4)
        rt_f = V3RunTask(rw_f, V3RunTaskConfig(parallel_lanes=True, brake_polish=bp_flag, seed=17))
        rt_f.env_lane_id[:] = 0
        rt_f.env_cat_id[:] = rt_f.active_categories.index("flat_micro")
        rt_f.bucket[:] = 0  # is_stop
        rw_f.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
        rw_f.torso_rot[:, 2, 2] = 0.20  # fallen!
        _, _, rew_f, done_f, _, _ = rt_f.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        assert bool(done_f.all()) and float(rew_f[0].item()) == pytest.approx(expected_fall_pen)

    def _settled_stop_reward(bp_flag: bool) -> float:
        rw_s = _make_16tile_world(4)
        rt_s = V3RunTask(rw_s, V3RunTaskConfig(parallel_lanes=True, brake_polish=bp_flag, seed=17))
        fm_i = rt_s.active_categories.index("flat_micro")
        rt_s.env_lane_id[:] = 0
        rt_s.env_cat_id[:] = fm_i
        rt_s.bucket[:] = 0
        rt_s.seg_elapsed[:] = 45
        rt_s.peak_run_vx[:] = 0.85
        cx_s = float(rt_s.cat_center_xy[fm_i, 0].item())
        rw_s.qpos[:, 0] = cx_s
        rw_s.qpos[:, 1] = 0.0
        rw_s.qpos[:, 2] = FLOOR_Z_BASE + 0.326
        rw_s.qvel[:] = 0.0
        rw_s.torso_com[:, 0] = cx_s
        rw_s.torso_com[:, 1] = 0.0
        rw_s.torso_com[:, 2] = FLOOR_Z_BASE + 0.326
        rt_s.prev_com.copy_(rw_s.torso_com)
        rw_s.foot_pos[:, 0] = torch.tensor([cx_s, 0.10, FLOOR_Z_BASE + 0.0045])
        rw_s.foot_pos[:, 1] = torch.tensor([cx_s, -0.10, FLOOR_Z_BASE + 0.0045])
        rw_s.foot_load_sub[:] = 55.0
        rw_s.foot_normal_sub[:] = 55.0
        rw_s.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
        rw_s.raw_height_scan[:] = -0.326
        _, _, rew_s, _, _, _ = rt_s.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(rew_s.mean().item())

    assert _settled_stop_reward(True) - _settled_stop_reward(False) == pytest.approx(8.0, abs=0.25)
    assert RUN_LANE_PROBS == (0.35, 0.25, 0.20, 0.20)

    # 5. StandUp R3c: --slope-polish preset (50/20/15/15 weights, -1.5*speed_xy^2 damping at up>=0.78, watchdog_near_zero=0.0)
    su_def = su_train.resolve_standup_train_hparams(su_train.build_parser().parse_args([]))
    assert su_def["slope_polish"] is False and float(su_def["watchdog_near_zero_threshold"]) == pytest.approx(0.01)
    su_sp = su_train.resolve_standup_train_hparams(
        su_train.build_parser().parse_args(["--slope-polish", "--arch", "foothold_conv2d", "--dual-critic"])
    )
    assert su_sp["slope_polish"] is True and su_sp["is_polish"] is True and float(su_sp["watchdog_near_zero_threshold"]) == 0.0

    # Build a synthetic multi-category fixture bank covering all 12 V3 categories across mass 0/1 & tier 3
    spec_l = spec_for("light", load_model("light"))

    class _MockStandupWorldR3c:
        def __init__(self, num_envs: int = 8) -> None:
            self.device = "cpu"
            self.num_envs = num_envs
            self.spec = spec_l
            self.mass = "light"
            self.layout = SimpleNamespace(
                tiles=[SimpleNamespace(tile_id=c, center_xy=(float(i * 10), 0.0)) for i, c in enumerate(V3_TERRAIN_CATEGORIES)]
            )
            self.qpos = torch.zeros((num_envs, 27), dtype=torch.float32)
            self.qpos[:, 3] = 1.0
            self.qvel = torch.zeros((num_envs, 26), dtype=torch.float32)
            self.torso_com = torch.zeros((num_envs, 3), dtype=torch.float32)
            self.torso_com[:, 2] = 0.32
            self.torso_xipos = self.torso_com.clone()
            self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1, 1)
            self.foot_pos = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
            self.foot_pos[:, 0, 1] = -0.135
            self.foot_pos[:, 1, 1] = 0.135
            self.foot_up = torch.ones((num_envs, 2), dtype=torch.float32)
            self.raw_height_scan = torch.full((num_envs, V3_HEIGHT_SCAN_DIM), -0.012, dtype=torch.float32)
            self.foot_load_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.foot_normal_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.head_bill_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.other_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.torso_xipos_z_sub = torch.full((num_envs, 2), 0.32, dtype=torch.float32)
            self.head_z_sub = torch.full((num_envs, 2), 0.55, dtype=torch.float32)
            self.self_pen_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.rom_excess_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.pos_power_sub = torch.full((num_envs, 2), 50.0, dtype=torch.float32)
            self.thermal = torch.zeros((num_envs, V3_N_JOINTS), dtype=torch.float32)
            self.leg_guard_gain = torch.ones((num_envs, 12), dtype=torch.float32)
            self.env_friction_scale = torch.ones(num_envs, dtype=torch.float32)
            self.env_damping_scale = torch.ones(num_envs, dtype=torch.float32)
            self.invalid = torch.zeros(num_envs, dtype=torch.bool)
            self.overflow = torch.zeros(num_envs, dtype=torch.int32)
            self.sensor_dr = SimpleNamespace(env_blind=torch.zeros(num_envs, dtype=torch.bool))

        def set_torso_wrench(self, wrench: torch.Tensor) -> None:
            del wrench

        def reset(self, mask: torch.Tensor, poses: torch.Tensor, vels: torch.Tensor, *, tile_ids=None) -> None:
            del tile_ids
            self.qpos[mask] = poses[mask]
            self.qvel[mask] = vels[mask]
            self.torso_com[mask, :2] = poses[mask, :2]
            self.torso_xipos[mask] = self.torso_com[mask]

        def step(self, target: torch.Tensor, *, apply_sensor_dr: bool = True, apply_dynamic_perturb: bool = False):
            del target, apply_sensor_dr, apply_dynamic_perturb
            return torch.ones((self.num_envs, 1), dtype=torch.float32), self.raw_height_scan.clone()

    sw = _MockStandupWorldR3c(num_envs=8)
    n_cats = len(V3_TERRAIN_CATEGORIES)
    q_rows, v_rows, t_rows, m_rows, ti_rows, f_rows = [], [], [], [], [], []
    for mid in range(2):
        for ci in range(n_cats):
            for fi in range(2):
                q = sw.spec.stand.copy()
                q[2] = 0.009
                q_rows.append(q)
                v_rows.append(np.zeros(26, dtype=np.float32))
                t_rows.append(ci)
                m_rows.append(mid)
                ti_rows.append(3)
                f_rows.append(fi)
    n_fix = len(q_rows)
    fix_path = tmp_path / "standup_r3c_test_fixtures.npz"
    np.savez(
        fix_path,
        qpos=np.asarray(q_rows, dtype=np.float32),
        qvel=np.asarray(v_rows, dtype=np.float32),
        tile_idx=np.asarray(t_rows, dtype=np.int32),
        mass_id=np.asarray(m_rows, dtype=np.int32),
        tier=np.asarray(ti_rows, dtype=np.int32),
        family_id=np.asarray(f_rows, dtype=np.int32),
        init_hb=np.zeros(n_fix, dtype=np.float32),
        init_excess=np.zeros((n_fix, V3_N_JOINTS), dtype=np.float32),
        init_self_pen=np.zeros(n_fix, dtype=np.float32),
    )

    st_sp = V3HostStandupTask(sw, fixtures_path=fix_path, disable_pull=True, slope_polish=True, use_dual_critic=True, seed=17)
    pool0 = st_sp.idx_table[0][3]
    w0 = st_sp.slope_polish_pool_w[0][3]
    cat_sum = {
        c: float(w0[st_sp.fix_tile_idx[pool0] == ci].sum().item())
        for ci, c in enumerate(V3_TERRAIN_CATEGORIES)
    }
    assert cat_sum["slopes_multi"] == pytest.approx(0.50, abs=1e-5)
    assert cat_sum["curbs_dropoffs"] + cat_sum["stairs_varied"] == pytest.approx(0.20, abs=1e-5)
    assert cat_sum["standup_clutter"] + cat_sum["rough_cobbles"] == pytest.approx(0.15, abs=1e-5)
    assert cat_sum["flat_micro"] == pytest.approx(0.15, abs=1e-5)

    # Verify -1.5 * speed_xy^2 damping activates ONLY when up >= 0.78 and slope_polish=True
    def _standup_damp_probe(sp_flag: bool, up_val: float, vx_val: float) -> float:
        sw_p = _MockStandupWorldR3c(num_envs=4)
        tk_p = V3HostStandupTask(sw_p, fixtures_path=fix_path, disable_pull=True, polish_mode=True, slope_polish=sp_flag, use_dual_critic=True, seed=17)
        tk_p.env_cat_id[:] = 0  # flat_micro on both probes so only slope_polish damping differs
        tk_p.in_stand_mode[:] = False
        tk_p.init_xy[:] = 0.0
        sw_p.qpos[:, :2] = 0.0
        sw_p.torso_com[:, :2] = 0.0
        sw_p.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
        sw_p.torso_rot[:, 2, 2] = up_val
        sw_p.qvel[:] = 0.0
        sw_p.qvel[:, 0] = vx_val
        _, _, _, _, _, st_out = tk_p.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        return float(st_out["rew_task"].mean().item())

    # At up=0.85, vx=0.5 m/s -> penalty = 1.5 * 0.25 = 0.375
    diff_up = _standup_damp_probe(False, 0.85, 0.5) - _standup_damp_probe(True, 0.85, 0.5)
    assert diff_up == pytest.approx(0.375, abs=1e-4)
    # At up=0.50 (< 0.78), vx=0.5 m/s -> penalty = 0.0
    diff_low = _standup_damp_probe(False, 0.50, 0.5) - _standup_damp_probe(True, 0.50, 0.5)
    assert diff_low == pytest.approx(0.0, abs=1e-5)

