"""Unit tests for Goose V3 StandUp sensors, PPO loop, fixture bank, and CPU 100 Hz evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.v3.abi import (
    V3_COMMAND_DIM,
    V3_EXTERO_AND_SCAN_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_MODES,
    V3_N_JOINTS,
    V3_NON_CYCLIC_CLOCK,
    V3_OBS_DIM,
    V3UnifiedTargets,
    mirror_v3_actions,
    mirror_v3_actor_obs,
)
from experiments.goose_v03_ppo.v3.common.ppo_v3 import V3PPOConfig, build_v3_ppo, load_v3_weights, run_v3_ppo_loop
from experiments.goose_v03_ppo.v3.standup.colab_run import build_parser as build_colab_parser
from experiments.goose_v03_ppo.v3.standup.eval import evaluate_standup_onnx, run_standup_trial
from experiments.goose_v03_ppo.v3.standup.fixtures import (
    HARD_CLIFF_CATEGORIES,
    POSE_FAMILIES,
    generate_eval_standup_cases,
    generate_standup_fixtures,
    load_standup_fixtures,
)
from experiments.goose_v03_ppo.v3.standup.task import (
    CLIFF4_CATEGORIES,
    CLIFF4_DRIFT_FREE_RADIUS_M,
    DRIFT_DECAY_SCALE_M,
    DRIFT_FREE_RADIUS_M,
    EARLY_TARGET_MARGIN_RAD,
    EARLY_TARGET_MARGIN_TICKS,
    HB_POLISH_TERM_FLOOR_N,
    KIPUP_ROM_EARLY_SETTLE_TICKS,
    KIPUP_ROM_EARLY_SETTLE_TOL_RAD,
    KIPUP_ROM_POLISH_FLOOR_RAD,
    KIPUP_ROM_POLISH_START_RAD,
    KIPUP_SOFT_EX_THRESH_RAD,
    OVERHANG_STAND_COM_ABOVE_FLOOR_M,
    OVERHANG_STAND_ROOT_ABOVE_FLOOR_M,
    STAND_STABLE_TICKS,
    STAND_TICK_V_MAX_MPS,
    STAND_TICK_W_MAX_RPS,
    UPRIGHT_JITTER_PENALTY_SCALE,
    UPRIGHT_JITTER_V_FLOOR_MPS,
    UPRIGHT_JITTER_V_THRESH_MPS,
    V3_STANDUP_SCALE,
    VOID_FAULT_PENALTY,
    V3HostStandupTask,
    mirror_standup_privileged_obs,
    standup_symmetry_augment,
)
from experiments.goose_v03_ppo.v3.standup.train import (
    build_parser as build_train_parser,
    resolve_standup_train_hparams,
)
from experiments.goose_v03_ppo.v3.terrain_arena import (
    V3_TERRAIN_CATEGORIES,
    V3CPUTerrainWorld,
    query_height_scan_cpu,
)


class _ToyV3Task:
    def __init__(self, num_envs: int = 8) -> None:
        self.world = SimpleNamespace(num_envs=num_envs, device="cpu")
        self.num_envs = num_envs
        self.step_count = 0
        self.progress = 0.0

    def set_progress(self, frac: float) -> None:
        self.progress = float(frac)

    def observe(self) -> TensorDict:
        actor = torch.zeros((self.num_envs, V3_OBS_DIM), dtype=torch.float32)
        hist_end = V3_HISTORY * V3_FRAME_DIM
        actor[:, hist_end - 4 : hist_end - 2] = torch.tensor(V3_NON_CYCLIC_CLOCK)
        actor[:, hist_end + 11 + V3_MODES.index("standup")] = 1.0
        actor[:, hist_end + V3_COMMAND_DIM] = 1.0  # extero_valid=1
        priv = torch.ones((self.num_envs, 16), dtype=torch.float32)
        return TensorDict({"actor": actor, "privileged": priv}, batch_size=[self.num_envs])

    def step(self, actions: torch.Tensor):
        self.step_count += 1
        obs = self.observe()
        reward = -0.1 * actions.square().mean(dim=1) + 0.25 + 0.02 * self.step_count
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        timeout = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.step_count % 4 == 0:
            done[:] = True
            timeout[:] = True
        stats = {
            "primary_metric_mean": torch.full((self.num_envs,), min(1.0, 0.05 * self.step_count)),
        }
        return obs, obs, reward, done, timeout, stats

    def snapshot(self) -> dict:
        return {"step_count": self.step_count, "progress": self.progress}

    def restore(self, state: dict) -> None:
        self.step_count = int(state["step_count"])
        self.progress = float(state["progress"])


@pytest.mark.parametrize("tile_id", ("flat_micro", "slopes_multi", "standup_clutter"))
def test_v3_cpu_world_extended_telemetry(tile_id: str) -> None:
    w = V3CPUTerrainWorld("light", tile_id=tile_id)
    tgt = w.data.qpos[w.drive.qadr].copy()
    out = w.step(tgt)
    assert out["foot_normal"].shape == (2,)
    assert float(out["foot_normal"].sum()) > 50.0
    assert out["torso_com"].shape == (3,)
    assert out["torso_rot"].shape == (3, 3)
    assert out["foot_pos"].shape == (2, 3)
    assert out["foot_up"].shape == (2,)
    assert len(out["head_beak_substeps_n"]) == 2
    assert math.isfinite(float(out["head_z_m"]))
    assert math.isfinite(float(out["torso_xipos_z_m"]))
    assert 0.0 <= float(out["rom_excess_nonbeak"]) <= float(out["rom_excess_all18"]) + 1e-12


def test_v3_ppo_loop_resume_best_and_init_weights(tmp_path: Path) -> None:
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.35, knee_bend=0.0, scale=V3_STANDUP_SCALE)
    out = tmp_path / "run_s1"

    cfg = V3PPOConfig(
        total_updates=4,
        horizon=4,
        seed=7,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        init_std=0.20,
        min_std=0.04,
        max_std=0.75,
        entropy_coef_start=0.005,
        entropy_coef_end=0.001,
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=2,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    res1 = run_v3_ppo_loop(_ToyV3Task(), action_map, out, cfg)
    assert res1["last_update"] == 4
    assert (out / "resume.pt").is_file()
    assert (out / "best_actor.onnx").is_file()
    assert (out / "actor.onnx").is_file()
    assert (out / "policy_v3.json").is_file()
    rows = [json.loads(line) for line in (out / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    for r in rows:
        assert 0.04 - 1e-6 <= r["std_min"] <= r["std_max"] <= 0.75 + 1e-6

    # Resume to update 6
    cfg2 = V3PPOConfig(
        total_updates=6,
        horizon=4,
        seed=7,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        init_std=0.20,
        min_std=0.04,
        max_std=0.75,
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=2,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    res2 = run_v3_ppo_loop(_ToyV3Task(), action_map, out, cfg2, resume_path="auto")
    assert res2["last_update"] == 6
    rows2 = [json.loads(line) for line in (out / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows2) == 6

    # Polish stage initialized cleanly from S1 checkpoint weights with tighter std + critic warmup
    out_polish = tmp_path / "run_s2"
    cfg_polish = V3PPOConfig(
        total_updates=3,
        horizon=4,
        seed=9,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        init_std=0.05,
        min_std=0.02,
        max_std=0.20,
        checkpoint_interval=3,
        export_interval=3,
        best_warmup_updates=1,
        critic_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    res_p = run_v3_ppo_loop(_ToyV3Task(), action_map, out_polish, cfg_polish, init_weights_path=out / "resume.pt")
    assert res_p["last_update"] == 3
    assert (out_polish / "actor.onnx").is_file()
    rows_p = [json.loads(line) for line in (out_polish / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows_p[0]["losses"].get("critic_warmup") == 1.0
    assert "critic_warmup" not in rows_p[1]["losses"]

    # Actor-only warmstart payload (no critic_state_dict) loads cleanly with init_std override
    ckpt_full = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
    actor_only_pt = tmp_path / "actor_only_ws.pt"
    torch.save({"actor_state_dict": ckpt_full["ppo"]["actor_state_dict"]}, actor_only_pt)
    out_ws = tmp_path / "run_ws"
    res_ws = run_v3_ppo_loop(_ToyV3Task(), action_map, out_ws, cfg_polish, init_weights_path=actor_only_pt)
    assert res_ws["last_update"] == 3
    rows_ws = [json.loads(line) for line in (out_ws / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert abs(rows_ws[0]["std_mean"] - 0.05) < 0.02


def test_v3_standup_fixtures_fast_smoke_and_eval_smoke(tmp_path: Path) -> None:
    fix_path = tmp_path / "fixtures_smoke.npz"
    out_fix = generate_standup_fixtures(fix_path, seed=17, fast_smoke=True, workers=1)
    assert out_fix.is_file()
    bank = load_standup_fixtures(out_fix)
    assert bank["qpos"].ndim == 2 and bank["qpos"].shape[1] == 27
    assert bank["qvel"].shape == (bank["qpos"].shape[0], 26)
    assert 0 in set(bank["mass_id"].tolist()) and 1 in set(bank["mass_id"].tolist())
    assert len(set(bank["tier"].tolist())) >= 3
    t3_cats = set(bank["tile_idx"][bank["tier"] == 3].tolist())
    assert len(t3_cats) == len(V3_TERRAIN_CATEGORIES)

    # Export a tiny V3 ONNX policy and run CPU 100 Hz held-out smoke eval (perceptive + blind)
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.35, knee_bend=0.0, scale=V3_STANDUP_SCALE)
    ppo_out = tmp_path / "ppo_eval_smoke"
    cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=11,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    run_v3_ppo_loop(_ToyV3Task(), action_map, ppo_out, cfg)

    cases = generate_eval_standup_cases(
        seed=9001,
        categories=("flat_micro",),
        masses=("light",),
        families=("supine",),
        workers=1,
    )
    assert len(cases) == 1
    eval_json = tmp_path / "eval_smoke.json"
    summary = evaluate_standup_onnx(
        ppo_out / "actor.onnx",
        out_json=eval_json,
        categories=("flat_micro",),
        masses=("light",),
        families=("supine",),
        sensor_modes=("perceptive", "blind"),
        seed=9001,
        workers=1,
        recover_max_s=0.2,
        hold_duration_s=0.1,
        render_videos=False,
    )
    assert eval_json.is_file()
    assert summary["total_trials"] == 2
    assert summary["overall"]["beak_quiet_rate"] == 1.0
    assert summary["by_sensor_mode"]["perceptive"]["count"] == 1
    assert summary["by_sensor_mode"]["blind"]["count"] == 1


def test_v3_bilateral_symmetry_involution_and_mujoco_equivariance() -> None:
    gen = torch.Generator().manual_seed(123)
    actor_obs = torch.randn((6, V3_OBS_DIM), generator=gen, dtype=torch.float32)
    priv_obs = torch.randn((6, 243), generator=gen, dtype=torch.float32)
    actions = torch.randn((6, V3_N_JOINTS), generator=gen, dtype=torch.float32)

    assert torch.allclose(mirror_v3_actor_obs(mirror_v3_actor_obs(actor_obs)), actor_obs, atol=1e-6)
    assert torch.allclose(mirror_standup_privileged_obs(mirror_standup_privileged_obs(priv_obs)), priv_obs, atol=1e-6)
    assert torch.allclose(mirror_v3_actions(mirror_v3_actions(actions)), actions, atol=1e-6)

    td = TensorDict({"actor": actor_obs, "privileged": priv_obs}, batch_size=[6])
    aug_obs, aug_act = standup_symmetry_augment(obs=td, actions=actions)
    assert aug_obs is not None and aug_act is not None
    assert tuple(aug_obs["actor"].shape) == (12, V3_OBS_DIM)
    assert tuple(aug_obs["privileged"].shape) == (12, 243)
    assert tuple(aug_act.shape) == (12, V3_N_JOINTS)

    only_obs, none_act = standup_symmetry_augment(obs=td, actions=None)
    assert only_obs is not None and none_act is None
    assert tuple(only_obs["actor"].shape) == (12, V3_OBS_DIM)

    none_obs, only_act = standup_symmetry_augment(obs=None, actions=actions)
    assert none_obs is None and only_act is not None
    assert tuple(only_act.shape) == (12, V3_N_JOINTS)


def test_v3_ppo_symmetry_and_freeze_actor_extero(tmp_path: Path) -> None:
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    class _SymToyTask:
        def __init__(self, num_envs: int = 8) -> None:
            self.world = SimpleNamespace(num_envs=num_envs, device="cpu")
            self.num_envs = num_envs
            self.step_count = 0
            self.gen = torch.Generator().manual_seed(99)

        def observe(self) -> TensorDict:
            actor = 0.2 * torch.randn((self.num_envs, V3_OBS_DIM), generator=self.gen, dtype=torch.float32)
            hist_end = V3_HISTORY * V3_FRAME_DIM
            actor[:, hist_end - 4 : hist_end - 2] = torch.tensor(V3_NON_CYCLIC_CLOCK)
            actor[:, hist_end + 11 + V3_MODES.index("standup")] = 1.0
            actor[:, V3_EXTERO_VALID_SLICE] = 1.0
            actor[:, V3_HEIGHT_SCAN_SLICE] = torch.linspace(-0.5, 0.4, V3_HEIGHT_SCAN_DIM)
            priv = 0.2 * torch.randn((self.num_envs, 243), generator=self.gen, dtype=torch.float32)
            return TensorDict({"actor": actor, "privileged": priv}, batch_size=[self.num_envs])

        def step(self, actions: torch.Tensor):
            self.step_count += 1
            obs = self.observe()
            reward = 0.2 - 0.05 * actions.square().mean(dim=1)
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            timeout = torch.zeros(self.num_envs, dtype=torch.bool)
            if self.step_count % 4 == 0:
                done[:] = True
                timeout[:] = True
            return obs, obs, reward, done, timeout, {"primary_metric_mean": torch.full((self.num_envs,), 0.4)}

    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.28, knee_bend=0.0, scale=V3_STANDUP_SCALE)
    out = tmp_path / "sym_extero_ppo"
    cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=23,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        checkpoint_interval=2,
        export_interval=2,
        best_warmup_updates=1,
        watchdog_enabled=False,
        freeze_actor_extero=True,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.25,
        primary_metric_key="primary_metric_mean",
    )
    res = run_v3_ppo_loop(_SymToyTask(), action_map, out, cfg, symmetry_fn=standup_symmetry_augment)
    assert res["last_update"] == 2
    rows = [json.loads(line) for line in (out / "training.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(math.isfinite(float(r["losses"]["symmetry"])) for r in rows)

    ckpt = torch.load(out / "resume.pt", map_location="cpu", weights_only=False)
    actor_sd = ckpt["ppo"]["actor_state_dict"]
    w0 = next(
        v
        for k, v in actor_sd.items()
        if isinstance(v, torch.Tensor) and "mlp" in k and v.ndim == 2 and v.shape[0] > 1 and v.shape[1] == V3_OBS_DIM
    )
    assert float(w0[:, V3_EXTERO_AND_SCAN_SLICE].abs().max()) == 0.0

    m = onnx.load(str(out / "actor.onnx"))
    w_onnx = next(
        numpy_helper.to_array(i)
        for i in m.graph.initializer
        if "mlp" in i.name
        and len(numpy_helper.to_array(i).shape) == 2
        and V3_OBS_DIM in numpy_helper.to_array(i).shape
        and min(numpy_helper.to_array(i).shape) > 1
    )
    w_in = w_onnx if w_onnx.shape[1] == V3_OBS_DIM else w_onnx.T
    assert float(np.max(np.abs(w_in[:, 270:458]))) == 0.0

    sess = ort.InferenceSession(str(out / "actor.onnx"), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(7)
    obs_perc = np.zeros((4, V3_OBS_DIM), dtype=np.float32)
    obs_perc[:, : V3_HISTORY * V3_FRAME_DIM + V3_COMMAND_DIM] = rng.normal(0.0, 0.3, (4, V3_HISTORY * V3_FRAME_DIM + V3_COMMAND_DIM)).astype(np.float32)
    obs_perc[:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_perc[:, V3_HEIGHT_SCAN_SLICE] = rng.uniform(-0.8, 0.5, (4, V3_HEIGHT_SCAN_DIM)).astype(np.float32)
    obs_blind = obs_perc.copy()
    obs_blind[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0
    y_perc = sess.run(None, {in_name: obs_perc})[0]
    y_blind = sess.run(None, {in_name: obs_blind})[0]
    assert float(np.max(np.abs(y_perc - y_blind))) == 0.0


def test_v3_standup_void_fall_during_recovery_fails_immediately(tmp_path: Path) -> None:
    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.35, knee_bend=0.0, scale=V3_STANDUP_SCALE)
    ppo_out = tmp_path / "ppo_void_test"
    cfg = V3PPOConfig(
        total_updates=1,
        horizon=2,
        seed=5,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        checkpoint_interval=1,
        export_interval=1,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    run_v3_ppo_loop(_ToyV3Task(), action_map, ppo_out, cfg)

    w = V3CPUTerrainWorld("light", tile_id="rough_cobbles")
    qpos = w.data.qpos.copy()
    qpos[0], qpos[1], qpos[2] = 0.0, 2.5, -0.5
    qvel = np.zeros(w.model.nv, dtype=np.float64)
    case = {
        "mass": "light",
        "tile_id": "rough_cobbles",
        "family": "supine",
        "seed": 17,
        "qpos": qpos.astype(np.float32),
        "qvel": qvel.astype(np.float32),
    }
    trace_p = tmp_path / "void_trace.npz"
    res = run_standup_trial(
        ppo_out / "actor.onnx",
        case,
        recover_max_s=8.0,
        hold_duration_s=10.0,
        trace_out=trace_p,
    )
    assert res["void_fell"] is True
    assert res["recovered"] is False
    assert res["held_10s"] is False
    assert res["recovery_time_s"] is None
    assert res["functional_stand_pass"] is False
    assert res["strict_pass"] is False
    with np.load(trace_p) as tr:
        assert float(tr["time"].max()) < 1.0


def test_v3_standup_cli_extero_unfrozen_defaults() -> None:
    train_p = build_train_parser()
    colab_p = build_colab_parser()
    assert "--freeze-actor-extero" not in train_p._option_string_actions
    assert "--freeze-actor-extero" not in colab_p._option_string_actions
    t_args = train_p.parse_args([])
    c_args = colab_p.parse_args([])
    assert t_args.actor_scan_init_scale is None
    assert t_args.blind_dropout is None
    assert t_args.actor_scan_weight_decay == pytest.approx(1e-4)
    assert c_args.actor_scan_init_scale == pytest.approx(0.05)
    assert c_args.actor_scan_weight_decay == pytest.approx(1e-4)

    hp_train = resolve_standup_train_hparams(t_args)
    assert hp_train["actor_scan_init_scale"] == pytest.approx(0.05)
    assert hp_train["blind_dropout_prob"] == pytest.approx(0.50)
    assert hp_train["init_std"] == pytest.approx(0.11)
    assert hp_train["min_std"] == pytest.approx(0.025)
    assert hp_train["max_std"] == pytest.approx(0.28)
    assert hp_train["lr"] == pytest.approx(2.5e-4)

    hp_polish_ws = resolve_standup_train_hparams(
        train_p.parse_args(["--stage", "polish", "--init-weights", "host_v3_s9/resume.pt"])
    )
    assert hp_polish_ws["actor_scan_init_scale"] is None
    assert hp_polish_ws["blind_dropout_prob"] == pytest.approx(0.30)
    assert hp_polish_ws["height_noise_std_m"] == pytest.approx(0.010)
    assert hp_polish_ws["patch_mask_prob"] == pytest.approx(0.15)
    assert hp_polish_ws["init_std"] == pytest.approx(0.036)
    assert hp_polish_ws["min_std"] == pytest.approx(0.015)
    assert hp_polish_ws["max_std"] == pytest.approx(0.09)
    assert hp_polish_ws["lr"] == pytest.approx(7.0e-5)

    hp_resume = resolve_standup_train_hparams(train_p.parse_args(["--resume", "host_v3_s9/resume.pt"]))
    assert hp_resume["actor_scan_init_scale"] is None

    hp_override = resolve_standup_train_hparams(
        train_p.parse_args(
            ["--stage", "polish", "--init-weights", "x.pt", "--actor-scan-init-scale", "0.25", "--blind-dropout", "0.20"]
        )
    )
    assert hp_override["actor_scan_init_scale"] == pytest.approx(0.25)
    assert hp_override["blind_dropout_prob"] == pytest.approx(0.20)


def test_v3_ppo_unfrozen_extero_learns_from_blind_warmstart(tmp_path: Path) -> None:
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper

    class _ScanRewardToyTask:
        def __init__(self, num_envs: int = 8) -> None:
            self.world = SimpleNamespace(num_envs=num_envs, device="cpu")
            self.num_envs = num_envs
            self.step_count = 0
            self.gen = torch.Generator().manual_seed(313)
            self._last_scan_sign = torch.ones(num_envs, dtype=torch.float32)

        def observe(self) -> TensorDict:
            actor = 0.1 * torch.randn((self.num_envs, V3_OBS_DIM), generator=self.gen, dtype=torch.float32)
            hist_end = V3_HISTORY * V3_FRAME_DIM
            actor[:, hist_end - 4 : hist_end - 2] = torch.tensor(V3_NON_CYCLIC_CLOCK)
            actor[:, hist_end + 11 + V3_MODES.index("standup")] = 1.0
            sign = torch.where(
                torch.rand(self.num_envs, generator=self.gen) < 0.5,
                torch.ones(self.num_envs),
                -torch.ones(self.num_envs),
            )
            self._last_scan_sign = sign
            actor[:, V3_EXTERO_VALID_SLICE] = 1.0
            actor[:, V3_HEIGHT_SCAN_SLICE] = 0.35 * sign[:, None]
            priv = 0.1 * torch.randn((self.num_envs, 243), generator=self.gen, dtype=torch.float32)
            return TensorDict({"actor": actor, "privileged": priv}, batch_size=[self.num_envs])

        def step(self, actions: torch.Tensor):
            self.step_count += 1
            reward = (actions[:, 8] * self._last_scan_sign).clamp(-1.0, 1.0) + 1.0
            obs = self.observe()
            done = torch.zeros(self.num_envs, dtype=torch.bool)
            timeout = torch.zeros(self.num_envs, dtype=torch.bool)
            if self.step_count % 4 == 0:
                done[:] = True
                timeout[:] = True
            return obs, obs, reward, done, timeout, {"primary_metric_mean": torch.full((self.num_envs,), 0.5)}

    spec = spec_for("light", load_model("light"))
    action_map = V3UnifiedTargets(spec, action_gain=0.28, knee_bend=0.0, scale=V3_STANDUP_SCALE)
    blind_dir = tmp_path / "blind_seed"
    cfg_blind = V3PPOConfig(
        total_updates=1,
        horizon=4,
        seed=11,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        checkpoint_interval=1,
        export_interval=1,
        best_warmup_updates=1,
        watchdog_enabled=False,
        freeze_actor_extero=True,
        use_symmetry=True,
        primary_metric_key="primary_metric_mean",
    )
    run_v3_ppo_loop(_ScanRewardToyTask(), action_map, blind_dir, cfg_blind, symmetry_fn=standup_symmetry_augment)

    unfrozen_dir = tmp_path / "unfrozen_s8"
    cfg_unfrozen = V3PPOConfig(
        total_updates=3,
        horizon=4,
        seed=19,
        device="cpu",
        skill="standup",
        hidden_dims=(32, 32),
        learning_rate=1e-3,
        init_std=0.10,
        min_std=0.02,
        max_std=0.25,
        actor_scan_init_scale=0.05,
        actor_scan_weight_decay=1e-4,
        freeze_actor_extero=False,
        use_symmetry=True,
        symmetry_mirror_loss_coeff=0.25,
        checkpoint_interval=3,
        export_interval=3,
        best_warmup_updates=1,
        watchdog_enabled=False,
        primary_metric_key="primary_metric_mean",
    )
    run_v3_ppo_loop(
        _ScanRewardToyTask(),
        action_map,
        unfrozen_dir,
        cfg_unfrozen,
        init_weights_path=blind_dir / "resume.pt",
        symmetry_fn=standup_symmetry_augment,
    )

    ckpt = torch.load(unfrozen_dir / "resume.pt", map_location="cpu", weights_only=False)
    actor_sd = ckpt["ppo"]["actor_state_dict"]
    w0 = next(
        v
        for k, v in actor_sd.items()
        if isinstance(v, torch.Tensor) and "mlp" in k and v.ndim == 2 and v.shape[0] > 1 and v.shape[1] == V3_OBS_DIM
    )
    assert float(w0[:, V3_HEIGHT_SCAN_SLICE].abs().max()) > 1e-6

    m = onnx.load(str(unfrozen_dir / "actor.onnx"))
    w_onnx = next(
        numpy_helper.to_array(i)
        for i in m.graph.initializer
        if "mlp" in i.name
        and len(numpy_helper.to_array(i).shape) == 2
        and V3_OBS_DIM in numpy_helper.to_array(i).shape
        and min(numpy_helper.to_array(i).shape) > 1
    )
    w_in = w_onnx if w_onnx.shape[1] == V3_OBS_DIM else w_onnx.T
    assert float(np.max(np.abs(w_in[:, 271:458]))) > 1e-6

    sess = ort.InferenceSession(str(unfrozen_dir / "actor.onnx"), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(13)
    obs_perc = np.zeros((4, V3_OBS_DIM), dtype=np.float32)
    obs_perc[:, : V3_HISTORY * V3_FRAME_DIM + V3_COMMAND_DIM] = rng.normal(
        0.0, 0.2, (4, V3_HISTORY * V3_FRAME_DIM + V3_COMMAND_DIM)
    ).astype(np.float32)
    obs_perc[:, V3_EXTERO_VALID_SLICE] = 1.0
    obs_perc[:, V3_HEIGHT_SCAN_SLICE] = rng.uniform(-0.8, 0.5, (4, V3_HEIGHT_SCAN_DIM)).astype(np.float32)
    obs_blind = obs_perc.copy()
    obs_blind[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0
    y_perc = sess.run(None, {in_name: obs_perc})[0]
    y_blind = sess.run(None, {in_name: obs_blind})[0]
    assert float(np.max(np.abs(y_perc - y_blind))) > 1e-6


def test_v3_standup_task_drift_containment_and_polish_strictness(tmp_path: Path) -> None:
    fix_path = tmp_path / "fixtures_task_unit.npz"
    generate_standup_fixtures(fix_path, seed=17, fast_smoke=True, workers=1)

    spec = spec_for("light", load_model("light"))

    class _MockStandupWorld:
        def __init__(self, num_envs: int = 4) -> None:
            self.device = "cpu"
            self.num_envs = num_envs
            self.spec = spec
            self.mass = "light"
            self.layout = SimpleNamespace(
                tiles=[SimpleNamespace(tile_id="flat_micro", center_xy=(0.0, 0.0))]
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

        def snapshot(self) -> dict:
            return {"qpos": self.qpos.clone(), "qvel": self.qvel.clone()}

        def restore(self, state: dict) -> None:
            self.qpos.copy_(state["qpos"])
            self.qvel.copy_(state["qvel"])

    world = _MockStandupWorld(num_envs=4)
    task = V3HostStandupTask(world, fixtures_path=fix_path, polish_mode=True, disable_pull=True, seed=17)

    # 1. Verify stand_ref_q knee cushion, non-beak mask, tightened drift constants & polish leg cushion
    assert DRIFT_FREE_RADIUS_M == pytest.approx(0.24)
    assert DRIFT_DECAY_SCALE_M == pytest.approx(0.25)
    assert bool(task.nonbeak_mask[5]) is False
    assert int(task.nonbeak_mask.sum().item()) == V3_N_JOINTS - 1
    assert torch.allclose(task.polish_cushion[:, :6], torch.full((1, 6), 0.085))
    assert torch.allclose(task.polish_cushion[:, 6:18], torch.full((1, 12), 0.105))
    assert float(task.stand_ref_q[5]) == 0.0
    assert float(task.stand_ref_q[9] - task.hard_lo[9]) >= 0.12
    assert float(task.hard_hi[15] - task.stand_ref_q[15]) >= 0.12

    # 2. Verify init_xy tracking & snapshot/restore parity
    snap = task.snapshot()
    assert "init_xy" in snap
    orig_xy = task.init_xy.clone()
    task.init_xy.add_(5.0)
    task.restore(snap)
    assert torch.allclose(task.init_xy, orig_xy)

    # 3. Verify smooth lateral drift containment (<= 0.45 m free, > 0.45 m strictly lower reward, non-suicidal)
    task.set_progress(0.0)
    task.in_stand_mode[:] = False
    task.hb_unloaded[:] = True
    task.passive_free[:] = True
    task.init_excess[:] = 0.0
    task.init_xy[:] = 0.0
    task.age[:] = 5
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = 0.011
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.qvel[:] = 0.0
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = 0.324
    world.torso_xipos[:] = world.torso_com
    world.torso_xipos_z_sub[:] = 0.324
    world.torso_rot[:] = torch.eye(3)[None, :, :]
    world.foot_pos[:, 0, 0] = 0.0
    world.foot_pos[:, 1, 0] = 0.0
    world.foot_pos[:, 0, 1] = -0.135
    world.foot_pos[:, 1, 1] = 0.135
    world.self_pen_sub[:] = 0.0
    world.rom_excess_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.other_force_sub[:] = 0.0
    # Env 0: in-place (0.20 m <= 0.45 m), Env 1: drifted (1.15 m > 0.45 m)
    world.qpos[0, 0] = 0.20
    world.torso_com[0, 0] = 0.20
    world.foot_pos[0, :, 0] = 0.20
    world.qpos[1, 0] = DRIFT_FREE_RADIUS_M + 0.70
    world.torso_com[1, 0] = DRIFT_FREE_RADIUS_M + 0.70
    world.foot_pos[1, :, 0] = DRIFT_FREE_RADIUS_M + 0.70
    task.prev_com.copy_(world.torso_com)

    _, _, rew, _, _, stats = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert float(rew[0]) > float(rew[1]) >= 0.0
    assert float(stats["xy_drift_max"]) >= DRIFT_FREE_RADIUS_M + 0.69

    # 4. Verify two-phase polish hard termination vs strict eval-anchored cleanliness:
    #    - At progress=0.0 & age=20 (kipup_tol=0.040): ROM 0.036 does NOT terminate, clears ep_rom_clean & gets soft pushback;
    #      ROM 0.045 (> 0.040) hard-terminates with zero reward.
    task.set_progress(0.0)
    task.in_stand_mode[:] = False
    task.age[:] = 20
    task.has_risen[:] = True
    task.self_pen_cleared[:] = True
    task.passive_free[:] = True
    task.init_excess[:] = 0.0
    task.ep_rom_clean[:] = True
    task.ep_sp_clean[:] = True
    task.ep_hb_clean[:] = True
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = 0.011
    world.torso_com[:, :2] = 0.0
    world.foot_pos[:, :, 0] = 0.0
    world.raw_height_scan[:] = -0.012
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.rom_excess_sub[:] = 0.0
    world.self_pen_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.rom_excess_sub[0, :] = 0.036
    world.rom_excess_sub[1, :] = 0.045
    world.rom_excess_sub[2, :] = 0.020  # > 0.012 soft pushback without breaching 0.025 eval gate
    _, _, rew_p0, done_p0, _, st_p0 = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_p0[0]) is False and bool(task.ep_rom_clean[0]) is False
    assert bool(done_p0[1]) is True and float(rew_p0[1]) == 0.0 and int(st_p0["rom_faults"]) >= 1
    assert bool(done_p0[2]) is False and bool(task.ep_rom_clean[2]) is True
    assert float(rew_p0[3]) > float(rew_p0[2]) > float(rew_p0[0]) >= 0.0

    #    - At progress=1.0 (age < 10 keeps early passive settle 0.042; age >= 10 tightens kipup_tol -> 0.024, hb_term=6.5 N):
    #      Early passive settle (age=5, ROM 0.030 <= 0.042), SP -2e-4 in [-5e-4, -1e-6), HB 6.0N in [5, 6.5)
    #      must NOT hard-terminate, yet MUST clear ep_*_clean flags anchored at eval.py thresholds.
    assert KIPUP_ROM_EARLY_SETTLE_TICKS == 10
    assert KIPUP_ROM_EARLY_SETTLE_TOL_RAD == pytest.approx(0.042)
    assert KIPUP_ROM_POLISH_START_RAD == pytest.approx(0.040)
    assert KIPUP_ROM_POLISH_FLOOR_RAD == pytest.approx(0.024)
    assert HB_POLISH_TERM_FLOOR_N == pytest.approx(6.5)
    task.set_progress(1.0)
    task.in_stand_mode[:] = False
    task.age[:] = 20
    task.age[0] = 5  # Early passive settle window (< 10 ticks) keeps 0.042 tolerance
    task.has_risen[:] = True
    task.self_pen_cleared[:] = True
    task.passive_free[:] = True
    task.init_excess[:] = 0.0
    task.ep_rom_clean[:] = True
    task.ep_sp_clean[:] = True
    task.ep_hb_clean[:] = True
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.rom_excess_sub[:] = 0.0
    world.self_pen_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.rom_excess_sub[0, :] = 0.030
    world.self_pen_sub[1, :] = -2.0e-4
    task.hb_high_rise_streak[2] = 4
    task.hb_cat_streak[2] = 4
    world.head_bill_force_sub[2, :] = 6.0
    _, _, rew_mid, done_mid, _, _ = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_mid[0]) is False and bool(task.ep_rom_clean[0]) is False
    assert bool(done_mid[1]) is False and bool(task.ep_sp_clean[1]) is False
    assert bool(done_mid[2]) is False and bool(task.ep_hb_clean[2]) is False
    assert float(rew_mid[3]) > float(rew_mid[0]) >= 0.0
    assert float(rew_mid[3]) > float(rew_mid[1]) >= 0.0

    #    - Beyond hard-termination floors at progress=1.0 & age=20 (ROM 0.026 > 0.024, SP -7e-4 < -5e-4, HB 7.0N >= 6.5N)
    #      MUST hard-terminate with zero reward (non-void faults stay non-suicidal at 0.0).
    task.age[:] = 20
    task.has_risen[:] = True
    task.self_pen_cleared[:] = True
    task.passive_free[:] = True
    task.init_excess[:] = 0.0
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.rom_excess_sub[:] = 0.0
    world.self_pen_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.rom_excess_sub[0, :] = 0.026
    world.self_pen_sub[1, :] = -7.0e-4
    task.hb_cat_streak[2] = 4
    task.hb_high_rise_streak[2] = 4
    world.head_bill_force_sub[2, :] = 7.0
    _, _, rew_strict, done_strict, _, st_strict = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_strict[0]) is True and float(rew_strict[0]) == 0.0 and int(st_strict["rom_faults"]) >= 1
    assert bool(done_strict[1]) is True and float(rew_strict[1]) == 0.0 and int(st_strict["sp_faults"]) >= 1
    assert bool(done_strict[2]) is True and float(rew_strict[2]) == 0.0 and int(st_strict["hb_faults"]) >= 1

    #    - Verify tightened void_fault = (qpos_z < -0.55) | (floor_z < -0.50) pays explicit -80.0 penalty
    #      vs safe curb dropoff (-0.26 / -0.15) which does NOT void-fault.
    assert VOID_FAULT_PENALTY == pytest.approx(-80.0)
    task.age[:] = 20
    task.in_stand_mode[:] = False
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.rom_excess_sub[:] = 0.0
    world.self_pen_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.qpos[:, 2] = 0.011
    world.raw_height_scan[:] = -0.012
    # Env 0: root dropped below -0.55
    world.qpos[0, 2] = -0.60
    # Env 1: root still at 0.0 but floor_z dropped below -0.50
    world.qpos[1, 2] = 0.0
    world.raw_height_scan[1, :] = -0.55
    # Env 2: lowest valid curb fixture (-0.2645, floor_z=-0.1510) -> must NOT void-fault
    world.qpos[2, 2] = -0.2645
    world.raw_height_scan[2, :] = 0.1135
    _, _, rew_void, done_void, _, st_void = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_void[0]) is True and float(rew_void[0]) == pytest.approx(-80.0)
    assert bool(done_void[1]) is True and float(rew_void[1]) == pytest.approx(-80.0)
    assert bool(done_void[2]) is False
    assert bool(done_void[3]) is False
    assert int(st_void["void_faults"]) == 2
    world.qpos[:, 2] = 0.011
    world.raw_height_scan[:] = -0.012

    # 5. Verify anti-floor-freeze gating: motionless fallen robot after age > 120 gets exact 0.0 reward
    #    (r_head_protect == 0 and r_alive == 0), while early recovery (age < 90) or rising (up >= 0.45 / com_h >= 0.22) is > 0.
    task.set_progress(1.0)
    task.in_stand_mode[:] = False
    task.hb_unloaded[:] = True
    task.has_risen[:] = False
    task.has_rolled_up[:] = False
    task.passive_free[:] = True
    task.init_excess[:] = 0.0
    task.init_xy[:] = 0.0
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = 0.011
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.qvel[:] = 0.0
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = 0.14
    world.torso_xipos[:] = world.torso_com
    world.torso_xipos_z_sub[:] = 0.14
    world.head_z_sub[:] = 0.26
    world.torso_rot[:] = torch.eye(3)[None, :, :]
    world.torso_rot[:, 2, 2] = 0.07
    world.other_force_sub[:] = 80.0
    world.foot_load_sub[:] = 0.0
    world.foot_normal_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.self_pen_sub[:] = 0.0
    world.rom_excess_sub[:] = 0.0
    task.best_com_h[:] = 0.20
    task.best_up[:] = 0.20
    task.prev_com.copy_(world.torso_com)
    # Env 0: stuck motionless on floor past age > 120 -> exact 0.0 reward
    task.age[0] = 125
    # Env 1: early tick (age < 90) -> r_head_protect & r_alive active (> 0)
    task.age[1] = 30
    # Env 2: age > 120 but actively rolling up (up >= 0.45) -> r_head_protect active (> 0)
    task.age[2] = 130
    world.torso_rot[2, 2, 2] = 0.50
    # Env 3: age > 120 and lifting CoM (com_h >= 0.22) -> r_head_protect active (> 0)
    task.age[3] = 130
    world.torso_com[3, 2] = 0.23
    world.torso_xipos[3, 2] = 0.23
    world.torso_xipos_z_sub[3, :] = 0.23
    task.best_com_h[3] = 0.30
    task.prev_com.copy_(world.torso_com)
    _, _, rew_freeze, done_freeze, _, _ = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_freeze[0]) is False
    assert float(rew_freeze[0]) == 0.0
    assert float(rew_freeze[1]) > 0.0
    assert float(rew_freeze[2]) > 0.0
    assert float(rew_freeze[3]) > 0.0

    # 6. Verify eval-aligned mode transition (STAND_STABLE_TICKS == 15, v_root <= 0.22, w_ang <= 0.35):
    #    Env 0,1 at (0.20, 0.32) MUST latch in_stand_mode; Env 2 (v=0.32 > 0.22) and Env 3 (w=0.55 > 0.35) MUST NOT.
    assert STAND_STABLE_TICKS == 15
    assert STAND_TICK_V_MAX_MPS == pytest.approx(0.22)
    assert STAND_TICK_W_MAX_RPS == pytest.approx(0.35)
    task.set_progress(0.0)
    task.in_stand_mode[:] = False
    task.stand_stable_ticks[:] = 0
    task.age[:] = 10
    world.qpos[:, :2] = 0.0
    task.init_xy[:] = 0.0
    world.qpos[:, 2] = 0.011
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.qvel[:] = 0.0
    world.qvel[:, 0] = 0.20
    world.qvel[:, 3] = 0.32
    world.qvel[2, 0] = 0.32
    world.qvel[3, 3] = 0.55
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = 0.270
    world.torso_xipos[:] = world.torso_com
    world.torso_xipos_z_sub[:] = 0.270
    world.torso_rot[:] = torch.eye(3)[None, :, :]
    world.torso_rot[:, 2, 2] = 0.91
    world.foot_load_sub[:] = 60.0
    world.foot_normal_sub[:] = 60.0
    world.foot_pos[:, 0, 0] = 0.0
    world.foot_pos[:, 1, 0] = 0.0
    world.self_pen_sub[:] = 0.0
    world.rom_excess_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.other_force_sub[:] = 0.0
    task.prev_com.copy_(world.torso_com)
    for _ in range(STAND_STABLE_TICKS):
        task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(task.in_stand_mode[0]) is True and bool(task.in_stand_mode[1]) is True
    assert bool(task.in_stand_mode[2]) is False and bool(task.in_stand_mode[3]) is False


def test_v3_standup_s10_polish_mining_primary_and_warmstart(tmp_path: Path) -> None:
    import mujoco
    from experiments.goose_v03_ppo.v3.abi import V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY, v3_artifacts_root

    # (a) Adaptive cat_fam_ema non-saturation across easy vs hard cells + (d) polish primary_progress
    fix_path = tmp_path / "fixtures_s10_unit.npz"
    generate_standup_fixtures(fix_path, seed=17, fast_smoke=True, workers=1)
    spec = spec_for("light", load_model("light"))

    class _S10MockWorld:
        def __init__(self, num_envs: int = 4) -> None:
            self.device = "cpu"
            self.num_envs = num_envs
            self.spec = spec
            self.mass = "light"
            self.layout = SimpleNamespace(
                tiles=[SimpleNamespace(tile_id="flat_micro", center_xy=(0.0, 0.0))]
            )
            self.qpos = torch.zeros((num_envs, 27), dtype=torch.float32)
            self.qpos[:, 2] = 0.011
            self.qpos[:, 3] = 1.0
            self.qvel = torch.zeros((num_envs, 26), dtype=torch.float32)
            self.torso_com = torch.zeros((num_envs, 3), dtype=torch.float32)
            self.torso_com[:, 2] = 0.324
            self.torso_xipos = self.torso_com.clone()
            self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1, 1)
            self.foot_pos = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
            self.foot_pos[:, 0, 1] = -0.135
            self.foot_pos[:, 1, 1] = 0.135
            self.foot_up = torch.ones((num_envs, 2), dtype=torch.float32)
            self.raw_height_scan = torch.full((num_envs, V3_HEIGHT_SCAN_DIM), -0.011, dtype=torch.float32)
            self.foot_load_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.foot_normal_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.head_bill_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.other_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.torso_xipos_z_sub = torch.full((num_envs, 2), 0.324, dtype=torch.float32)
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

    world = _S10MockWorld(num_envs=4)
    task = V3HostStandupTask(world, fixtures_path=fix_path, episode_s=2.0, polish_mode=True, disable_pull=True, seed=17)

    # (d) Polish primary_progress prefers strict/func hold over early noisy stand:
    # Env 0: ~in_stand_mode (even with curr_stand_now=True) -> 0.0
    # Env 1: in_stand_mode + stand_ok_now, but ep_hb_clean=False -> 0.0
    # Env 2: in_stand_mode + func_stand_now, ep_rom_clean=False -> 0.20
    # Env 3: in_stand_mode + strict_stand_now + in-place -> 1.00
    task.set_progress(0.5)
    task.age[:] = 10
    task.tier[:] = 3
    task.init_xy[:] = 0.0
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = 0.011
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.qvel[:] = 0.0
    world.torso_com[:, :2] = 0.0
    world.torso_com[:, 2] = 0.324
    world.torso_xipos[:] = world.torso_com
    world.torso_xipos_z_sub[:] = 0.324
    world.torso_rot[:] = torch.eye(3)[None, :, :]
    world.foot_pos[:, 0, 0] = 0.0
    world.foot_pos[:, 1, 0] = 0.0
    world.foot_pos[:, 0, 1] = -0.135
    world.foot_pos[:, 1, 1] = 0.135
    world.raw_height_scan[:] = -0.011
    world.foot_load_sub[:] = 60.0
    world.foot_normal_sub[:] = 60.0
    world.head_bill_force_sub[:] = 0.0
    world.other_force_sub[:] = 0.0
    world.self_pen_sub[:] = 0.0
    world.rom_excess_sub[:] = 0.0
    task.hb_unloaded[:] = True
    task.passive_free[:] = True
    task.init_excess[:] = 0.0
    task.prev_com.copy_(world.torso_com)

    for env_idx, (mode, hb_c, rom_c, sp_c, expected) in enumerate(
        [
            (False, True, True, True, 0.0),
            (True, False, True, True, 0.0),
            (True, True, False, True, 0.20),
            (True, True, True, True, 1.00),
        ]
    ):
        task.in_stand_mode[:] = mode
        task.stand_stable_ticks[:] = 0
        task.ep_hb_clean[:] = hb_c
        task.ep_rom_clean[:] = rom_c
        task.ep_sp_clean[:] = sp_c
        task.age[:] = 10
        _, _, _, _, _, st_p = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        assert float(st_p["primary_metric_mean"].mean().item()) == pytest.approx(expected, abs=1e-5), f"case {env_idx}"

    # (a) Adaptive cat_fam_ema updates from 0.70*ep_func_ok + 0.30*ep_strict_ok and avoids saturation across easy vs hard cells
    task.cat_fam_ema.fill_(0.50)
    easy_cat, hard_cat, fam = 0, 3, 1
    for _ in range(40):
        task.tier[:] = 3
        task.env_cat_id[0] = easy_cat  # func_ok=True, rom_clean=False -> target 0.70
        task.env_cat_id[1] = easy_cat  # strict_ok=True -> target 1.00 (mean easy = 0.85)
        task.env_cat_id[2] = hard_cat  # failed / unrecovered -> target 0.00
        task.env_cat_id[3] = hard_cat  # failed / unrecovered -> target 0.00
        task.env_fam_id[:] = fam
        task.age[:] = task.episode_ticks - 1
        task.in_stand_mode[:] = torch.tensor([True, True, False, False])
        task.ep_hb_clean[:] = True
        task.ep_sp_clean[:] = True
        task.ep_rom_clean[:] = torch.tensor([False, True, False, False])
        task.init_xy[:] = 0.0
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = 0.011
        world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
        world.raw_height_scan[:] = -0.011
        world.rom_excess_sub[:] = 0.0
        world.self_pen_sub[:] = 0.0
        world.head_bill_force_sub[:] = 0.0
        task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))

    ema_easy = float(task.cat_fam_ema[easy_cat, fam].item())
    ema_hard = float(task.cat_fam_ema[hard_cat, fam].item())
    assert ema_easy > 0.75
    assert ema_hard < 0.10
    w_easy = min(4.5, max(0.5, 1.0 / (ema_easy + 0.12)))
    w_hard = min(4.5, max(0.5, 1.0 / (ema_hard + 0.12)))
    assert w_easy < 1.3  # NOT saturated at 4.5!
    assert w_hard >= 4.0  # hard cell gets ~4x weight over easy cell
    assert w_hard / w_easy > 3.0

    # (b) Verify scan_init_scale=None preserves unfrozen extero weights BIT-EXACT on synthetic + real host_v3_s9/resume.pt
    class _ShapeTask:
        def __init__(self, num_envs: int = 4) -> None:
            self.world = SimpleNamespace(num_envs=num_envs, device="cpu")
            self.num_envs = num_envs

        def observe(self) -> TensorDict:
            return TensorDict(
                {
                    "actor": torch.zeros((self.num_envs, V3_OBS_DIM), dtype=torch.float32),
                    "privileged": torch.zeros((self.num_envs, 243), dtype=torch.float32),
                },
                batch_size=[self.num_envs],
            )

    cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=91,
        device="cpu",
        skill="standup",
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=0.036,
        min_std=0.015,
        max_std=0.09,
        actor_scan_init_scale=None,
        actor_scan_weight_decay=1e-4,
        freeze_actor_extero=False,
        critic_warmup_updates=2,
        watchdog_enabled=False,
    )
    ppo = build_v3_ppo(_ShapeTask(), cfg)
    first_lin = next(
        m for m in ppo.actor.mlp.modules() if isinstance(m, torch.nn.Linear) and int(m.in_features) == V3_OBS_DIM
    )
    with torch.no_grad():
        first_lin.weight[:, V3_EXTERO_AND_SCAN_SLICE].fill_(0.007)
    synth_ckpt = tmp_path / "synth_resume.pt"
    torch.save({"ppo": ppo.save(), "update": 1200}, synth_ckpt)

    ppo2 = build_v3_ppo(_ShapeTask(), cfg)
    load_v3_weights(ppo2, synth_ckpt, init_std=0.036, actor_scan_init_scale=None, freeze_actor_extero=False)
    lin2 = next(
        m for m in ppo2.actor.mlp.modules() if isinstance(m, torch.nn.Linear) and int(m.in_features) == V3_OBS_DIM
    )
    assert bool(lin2.weight.requires_grad) is True
    assert float(lin2.weight[:, V3_EXTERO_AND_SCAN_SLICE].abs().max().item()) == pytest.approx(0.007, abs=1e-7)
    assert float(ppo2.actor.distribution.log_std_param.detach().exp().mean().item()) == pytest.approx(0.036, abs=1e-5)

    s9_resume = v3_artifacts_root() / "standup" / "host_v3_s9" / "resume.pt"
    if s9_resume.is_file():
        raw_ckpt = torch.load(s9_resume, map_location="cpu", weights_only=False)
        raw_sd = raw_ckpt["ppo"]["actor_state_dict"]
        raw_w0 = next(
            v
            for k, v in raw_sd.items()
            if isinstance(v, torch.Tensor) and "mlp" in k and v.ndim == 2 and v.shape[1] == V3_OBS_DIM
        )
        ppo3 = build_v3_ppo(_ShapeTask(), cfg)
        load_v3_weights(ppo3, s9_resume, init_std=0.036, actor_scan_init_scale=None, freeze_actor_extero=False)
        lin3 = next(
            m for m in ppo3.actor.mlp.modules() if isinstance(m, torch.nn.Linear) and int(m.in_features) == V3_OBS_DIM
        )
        assert bool(lin3.weight.requires_grad) is True
        ex_loaded = lin3.weight.detach()[:, V3_EXTERO_AND_SCAN_SLICE]
        ex_raw = raw_w0.detach()[:, V3_EXTERO_AND_SCAN_SLICE]
        assert float((ex_loaded - ex_raw).abs().max().item()) == 0.0
        assert float(ex_loaded.norm().item()) > 2.0
        assert float(ppo3.actor.distribution.log_std_param.detach().exp().mean().item()) == pytest.approx(0.036, abs=1e-5)

    # (c) Verify 0 false void_fault across ALL settled poses in standup_fixtures_v3_s8.npz (or standup_fixtures_v3.npz)
    s8_fix = v3_artifacts_root() / "standup" / "standup_fixtures_v3_s8.npz"
    if not s8_fix.is_file():
        s8_fix = fix_path
    bank = load_standup_fixtures(s8_fix)
    qp = bank["qpos"]
    mid = bank["mass_id"]
    assert float(qp[:, 2].min()) > -0.55
    w_l = V3CPUTerrainWorld("light", tile_id="flat_micro", arena=True, categories=V3_TERRAIN_CATEGORIES)
    w_h = V3CPUTerrainWorld("heavy", tile_id="flat_micro", arena=True, categories=V3_TERRAIN_CATEGORIES)
    f_l = [w_l.model.body(name).id for name in ("left_ankle_roll", "right_ankle_roll")]
    f_h = [w_h.model.body(name).id for name in ("left_ankle_roll", "right_ankle_roll")]
    min_floor_z = float("inf")
    false_voids = 0
    for i in range(int(qp.shape[0])):
        w_cur = w_h if int(mid[i]) == 1 else w_l
        fids = f_h if int(mid[i]) == 1 else f_l
        w_cur.data.qpos[:] = qp[i]
        w_cur.data.qvel[:] = 0.0
        mujoco.mj_forward(w_cur.model, w_cur.data)
        scan = query_height_scan_cpu(w_cur.model, w_cur.data)
        patch = scan.reshape(V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)[3:6, 4:7].reshape(9)
        valid = patch > -0.95
        if bool(valid.any()):
            rel = float(patch[valid].mean())
        else:
            rel = min(float(w_cur.data.xpos[fid, 2]) for fid in fids) - float(qp[i, 2]) - 0.032
        fz = float(qp[i, 2]) + rel
        if fz < min_floor_z:
            min_floor_z = fz
        if float(qp[i, 2]) < -0.55 or fz < -0.50:
            false_voids += 1
    assert false_voids == 0
    assert min_floor_z > -0.50


def test_v3_standup_s11_void_penalty_cliff_support_early_margin_and_overhang_crouch(tmp_path: Path) -> None:
    from experiments.goose_v03_ppo.v3.abi import v3_artifacts_root

    fix_path = tmp_path / "fixtures_s11_unit.npz"
    generate_standup_fixtures(fix_path, seed=17, fast_smoke=True, workers=1)
    spec = spec_for("light", load_model("light"))

    class _S11MockWorld:
        def __init__(self, num_envs: int = 4) -> None:
            self.device = "cpu"
            self.num_envs = num_envs
            self.spec = spec
            self.mass = "light"
            self.layout = SimpleNamespace(
                tiles=[SimpleNamespace(tile_id="flat_micro", center_xy=(0.0, 0.0))]
            )
            self.qpos = torch.zeros((num_envs, 27), dtype=torch.float32)
            self.qpos[:, 2] = 0.011
            self.qpos[:, 3] = 1.0
            self.qvel = torch.zeros((num_envs, 26), dtype=torch.float32)
            self.torso_com = torch.zeros((num_envs, 3), dtype=torch.float32)
            self.torso_com[:, 2] = 0.324
            self.torso_xipos = self.torso_com.clone()
            self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1, 1)
            self.foot_pos = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
            self.foot_pos[:, 0, 1] = -0.135
            self.foot_pos[:, 1, 1] = 0.135
            self.foot_up = torch.ones((num_envs, 2), dtype=torch.float32)
            self.raw_height_scan = torch.full((num_envs, V3_HEIGHT_SCAN_DIM), -0.011, dtype=torch.float32)
            self.foot_load_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.foot_normal_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.head_bill_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.other_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.torso_xipos_z_sub = torch.full((num_envs, 2), 0.324, dtype=torch.float32)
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

    world = _S11MockWorld(num_envs=4)
    task = V3HostStandupTask(world, fixtures_path=fix_path, polish_mode=True, disable_pull=True, seed=17)

    def _set_clean_upright() -> None:
        task.set_progress(1.0)
        task.in_stand_mode[:] = False
        task.age[:] = 10
        task.env_cat_id[:] = 0
        task.hb_unloaded[:] = True
        task.has_risen[:] = True
        task.passive_free[:] = True
        task.init_excess[:] = 0.0
        task.ep_rom_clean[:] = True
        task.ep_sp_clean[:] = True
        task.ep_hb_clean[:] = True
        task.init_xy[:] = 0.0
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = 0.011
        world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
        world.qvel[:] = 0.0
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = 0.324
        world.torso_xipos[:] = world.torso_com
        world.torso_xipos_z_sub[:] = 0.324
        world.head_z_sub[:] = 0.54
        world.torso_rot[:] = torch.eye(3)[None, :, :]
        world.foot_pos[:, 0, 0] = 0.0
        world.foot_pos[:, 1, 0] = 0.0
        world.foot_pos[:, 0, 1] = -0.135
        world.foot_pos[:, 1, 1] = 0.135
        world.raw_height_scan[:] = -0.011
        world.foot_load_sub[:] = 60.0
        world.foot_normal_sub[:] = 60.0
        world.head_bill_force_sub[:] = 0.0
        world.other_force_sub[:] = 0.0
        world.self_pen_sub[:] = 0.0
        world.rom_excess_sub[:] = 0.0
        task.best_com_h[:] = 0.324
        task.best_up[:] = 1.0
        task.prev_com.copy_(world.torso_com)

    # 1. Cliff-support shaping (valid_patch_frac): full solid 17x11 terrain > cliff-edge overhang
    #    (keep center 3x3 under-foot rows 3..5 intact while front rows 8..16 overhang void -> identical floor_z)
    _set_clean_upright()
    world.raw_height_scan[1, 88:] = -1.0  # 99/187 (~53%) of local heightmap overhangs void
    _, _, rew_cliff, _, _, st_cliff = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert float(rew_cliff[0]) > float(rew_cliff[1]) > 0.0
    assert 0.5 < float(st_cliff["valid_patch_frac_mean"].mean().item()) < 0.99

    # 2. Early-tick (age < 40) target-margin penalty (0.08 rad inside hard stops):
    #    Env 0: safe midpoint targets (tgt_stop_dist >> 0.08 rad) at age=10
    #    Env 1: hard-stop targets (tgt_stop_dist == 0.0 rad) at age=10 -> early-tick penalty active
    #    Env 2: same hard-stop targets at age=50 (>= 40) -> early-tick penalty inactive (> Env 1)
    assert EARLY_TARGET_MARGIN_TICKS == 40
    assert EARLY_TARGET_MARGIN_RAD == pytest.approx(0.08)
    _set_clean_upright()
    task.age[:] = 10
    task.age[2] = 50
    mid_tgt = 0.5 * (task.hard_lo + task.hard_hi)
    mid_tgt[5] = 0.0
    mid_enc = task.actions.encode(mid_tgt[None, :]).clamp(-0.98, 0.98)
    mid_raw = torch.atanh(mid_enc) / 0.28
    # Push all 12 leg joints all the way to their hard stops via raw=+-20
    stop_raw = mid_raw.clone()
    stop_raw[:, 6:18] = 20.0
    raw_act = mid_raw.repeat(4, 1)
    raw_act[1] = stop_raw[0]
    raw_act[2] = stop_raw[0]
    tgt_preview = task.actions(raw_act, task.observe()["actor"]).detach()
    task.last_target.copy_(tgt_preview)
    task.prev_target_delta.zero_()
    _, _, rew_early, _, _, _ = task.step(raw_act)
    assert float(rew_early[0]) > float(rew_early[1]) > 0.0
    assert float(rew_early[2]) > float(rew_early[1]) > 0.0

    # 3. Overhang ceiling-aware low-crouch target stand height:
    #    On overhangs, crouching at (root_h=-0.045, com_h=0.285 >= 0.25, head_h=0.54) strictly beats
    #    standing tall at (root_h=+0.011, com_h=0.326, head_h=0.66).
    assert OVERHANG_STAND_COM_ABOVE_FLOOR_M >= 0.25
    _set_clean_upright()
    task.env_cat_id[:] = task.overhang_cat_id
    task.in_stand_mode[:] = True
    # Env 0: ceiling-safe crouch on overhangs
    world.qpos[0, 2] = OVERHANG_STAND_ROOT_ABOVE_FLOOR_M
    world.raw_height_scan[0, :] = -OVERHANG_STAND_ROOT_ABOVE_FLOOR_M
    world.torso_com[0, 2] = OVERHANG_STAND_COM_ABOVE_FLOOR_M
    world.torso_xipos[0, 2] = OVERHANG_STAND_COM_ABOVE_FLOOR_M
    world.torso_xipos_z_sub[0, :] = OVERHANG_STAND_COM_ABOVE_FLOOR_M
    world.head_z_sub[0, :] = 0.54
    world.qpos[0, task.qadr] = task.overhang_stand_ref_q
    # Env 1: tall upright stance striking overhang zone
    world.qpos[1, 2] = 0.011
    world.raw_height_scan[1, :] = -0.011
    world.torso_com[1, 2] = 0.326
    world.torso_xipos[1, 2] = 0.326
    world.torso_xipos_z_sub[1, :] = 0.326
    world.head_z_sub[1, :] = 0.66
    world.qpos[1, task.qadr] = task.stand_ref_q
    task.prev_com.copy_(world.torso_com)
    _, _, rew_ovr, done_ovr, _, _ = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(done_ovr[0]) is False and bool(done_ovr[1]) is False
    assert float(rew_ovr[0]) > float(rew_ovr[1]) > 0.0

    # 4. Verify standup_fixtures_v3_s11.npz (if generated) meets >= 180 on ALL 5 hard cliff tiles + 100% finite
    s11_fix = v3_artifacts_root() / "standup" / "standup_fixtures_v3_s11.npz"
    if s11_fix.is_file():
        b11 = load_standup_fixtures(s11_fix)
        assert bool(np.isfinite(b11["qpos"]).all()) and bool(np.isfinite(b11["qvel"]).all())
        assert float(b11["qpos"][:, 2].min()) > -0.55
        for cat in HARD_CLIFF_CATEGORIES:
            cid = V3_TERRAIN_CATEGORIES.index(cat)
            cnt = int(np.sum(b11["tile_idx"] == cid))
            assert cnt >= 180, f"{cat} has only {cnt} < 180 settled fixtures"

    # 5. Verify live host_v3_s10/resume.pt warm-start preserves unfrozen w0[:, 270:458] bit-exact
    s10_resume = v3_artifacts_root() / "standup" / "host_v3_s10" / "resume.pt"
    if s10_resume.is_file():
        class _ShapeTask:
            def __init__(self, num_envs: int = 4) -> None:
                self.world = SimpleNamespace(num_envs=num_envs, device="cpu")
                self.num_envs = num_envs

            def observe(self) -> TensorDict:
                return TensorDict(
                    {
                        "actor": torch.zeros((self.num_envs, V3_OBS_DIM), dtype=torch.float32),
                        "privileged": torch.zeros((self.num_envs, 243), dtype=torch.float32),
                    },
                    batch_size=[self.num_envs],
                )

        cfg = V3PPOConfig(
            total_updates=2,
            horizon=4,
            seed=111,
            device="cpu",
            skill="standup",
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=0.036,
            min_std=0.015,
            max_std=0.09,
            actor_scan_init_scale=None,
            actor_scan_weight_decay=1e-4,
            freeze_actor_extero=False,
            critic_warmup_updates=2,
            watchdog_enabled=False,
        )
        raw_ckpt = torch.load(s10_resume, map_location="cpu", weights_only=False)
        raw_sd = raw_ckpt["ppo"]["actor_state_dict"]
        raw_w0 = next(
            v
            for k, v in raw_sd.items()
            if isinstance(v, torch.Tensor) and "mlp" in k and v.ndim == 2 and v.shape[1] == V3_OBS_DIM
        )
        ppo_s11 = build_v3_ppo(_ShapeTask(), cfg)
        load_v3_weights(ppo_s11, s10_resume, init_std=0.036, actor_scan_init_scale=None, freeze_actor_extero=False)
        lin_s11 = next(
            m for m in ppo_s11.actor.mlp.modules() if isinstance(m, torch.nn.Linear) and int(m.in_features) == V3_OBS_DIM
        )
        assert bool(lin_s11.weight.requires_grad) is True
        ex_loaded = lin_s11.weight.detach()[:, V3_EXTERO_AND_SCAN_SLICE]
        ex_raw = raw_w0.detach()[:, V3_EXTERO_AND_SCAN_SLICE]
        assert float((ex_loaded - ex_raw).abs().max().item()) == 0.0
        assert float(ex_loaded.norm().item()) > 2.5
        assert float(ppo_s11.actor.distribution.log_std_param.detach().exp().mean().item()) == pytest.approx(0.036, abs=1e-5)


def test_v3_standup_s12_in_stand_gating_jitter_kipup_void_and_cliff4_mining(tmp_path: Path) -> None:
    from experiments.goose_v03_ppo.v3.abi import v3_artifacts_root

    fix_path = tmp_path / "fixtures_s12_unit.npz"
    generate_standup_fixtures(fix_path, seed=17, fast_smoke=True, workers=1)
    spec = spec_for("light", load_model("light"))

    class _S12MockWorld:
        def __init__(self, num_envs: int = 4) -> None:
            self.device = "cpu"
            self.num_envs = num_envs
            self.spec = spec
            self.mass = "light"
            self.layout = SimpleNamespace(
                tiles=[SimpleNamespace(tile_id="flat_micro", center_xy=(0.0, 0.0))]
            )
            self.qpos = torch.zeros((num_envs, 27), dtype=torch.float32)
            self.qpos[:, 2] = 0.011
            self.qpos[:, 3] = 1.0
            self.qvel = torch.zeros((num_envs, 26), dtype=torch.float32)
            self.torso_com = torch.zeros((num_envs, 3), dtype=torch.float32)
            self.torso_com[:, 2] = 0.324
            self.torso_xipos = self.torso_com.clone()
            self.torso_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(num_envs, 1, 1)
            self.foot_pos = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
            self.foot_pos[:, 0, 1] = -0.135
            self.foot_pos[:, 1, 1] = 0.135
            self.foot_up = torch.ones((num_envs, 2), dtype=torch.float32)
            self.raw_height_scan = torch.full((num_envs, V3_HEIGHT_SCAN_DIM), -0.011, dtype=torch.float32)
            self.foot_load_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.foot_normal_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.head_bill_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.other_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.torso_xipos_z_sub = torch.full((num_envs, 2), 0.324, dtype=torch.float32)
            self.head_z_sub = torch.full((num_envs, 2), 0.54, dtype=torch.float32)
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

    world = _S12MockWorld(num_envs=4)
    task = V3HostStandupTask(world, fixtures_path=fix_path, polish_mode=True, disable_pull=True, seed=17)

    def _set_clean_upright() -> None:
        task.set_progress(1.0)
        task.in_stand_mode[:] = False
        task.stand_stable_ticks[:] = 0
        task.age[:] = 20
        task.env_cat_id[:] = V3_TERRAIN_CATEGORIES.index("flat_micro")
        task.env_fam_id[:] = POSE_FAMILIES.index("supine")
        task.hb_unloaded[:] = True
        task.has_risen[:] = True
        task.passive_free[:] = True
        task.init_excess[:] = 0.0
        task.init_self_pen[:] = 0.0
        task.self_pen_cleared[:] = True
        task.hb_low_streak[:] = 0
        task.hb_high_rise_streak[:] = 0
        task.hb_cat_streak[:] = 0
        task.ep_rom_clean[:] = True
        task.ep_sp_clean[:] = True
        task.ep_hb_clean[:] = True
        task.ep_max_rom[:] = 0.0
        task.kipup_max_rom[:] = 0.0
        task.hold_max_rom[:] = 0.0
        task.init_xy[:] = 0.0
        world.qpos[:, :2] = 0.0
        world.qpos[:, 2] = 0.011
        world.qpos[:, 3] = 1.0
        world.qpos[:, 4:7] = 0.0
        world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
        world.qvel[:] = 0.0
        world.torso_com[:, :2] = 0.0
        world.torso_com[:, 2] = 0.324
        world.torso_xipos[:] = world.torso_com
        world.torso_xipos_z_sub[:] = 0.324
        world.head_z_sub[:] = 0.54
        world.torso_rot[:] = torch.eye(3)[None, :, :]
        world.foot_pos[:, 0, 0] = 0.0
        world.foot_pos[:, 1, 0] = 0.0
        world.foot_pos[:, 0, 1] = -0.135
        world.foot_pos[:, 1, 1] = 0.135
        world.raw_height_scan[:] = -0.011
        world.foot_load_sub[:] = 60.0
        world.foot_normal_sub[:] = 60.0
        world.head_bill_force_sub[:] = 0.0
        world.other_force_sub[:] = 0.0
        world.self_pen_sub[:] = 0.0
        world.rom_excess_sub[:] = 0.0
        task.best_com_h[:] = 0.324
        task.best_up[:] = 1.0
        task.prev_com.copy_(world.torso_com)
        task.previous.zero_()
        task._update_command(torch.ones(4, dtype=torch.bool))
        task.history[:] = task._frame()[:, None]

    # 1. Strict in_stand_mode gating on r_clean_bonus (+28.5) + stillness gating + exact upright-jitter penalty
    assert UPRIGHT_JITTER_V_THRESH_MPS == pytest.approx(0.22)
    assert UPRIGHT_JITTER_V_FLOOR_MPS == pytest.approx(0.18)
    assert UPRIGHT_JITTER_PENALTY_SCALE == pytest.approx(1.50)
    _set_clean_upright()
    task.in_stand_mode[0] = True   # quiet stand mode -> unlocks full r_clean_bonus (~+28.5)
    task.in_stand_mode[1] = False  # quiet pre-stand -> r_clean_bonus == 0, only small 0.20*calm bridge
    task.in_stand_mode[2] = False  # vibrating upright v=0.45 m/s -> still_gate ~ 0 + upright jitter penalty
    task.in_stand_mode[3] = False  # faster upright jitter v=0.80 m/s -> deeper exact -1.50*(v-0.18) penalty
    world.qvel[2, 0] = 0.45
    world.qvel[3, 0] = 0.80
    # Use stand_ref_q action (far from hard stops -> quality ~ 1.0) and zero target delta across all 4 envs
    stand_enc = task.actions.encode(task.stand_ref_q[None, :]).clamp(-0.98, 0.98)
    stand_raw = (torch.atanh(stand_enc) / 0.28).repeat(4, 1)
    tgt_stand = task.actions(stand_raw, task.observe()["actor"]).detach()
    task.last_target.copy_(tgt_stand)
    task.prev_target_delta.zero_()
    _, _, rew_gate, done_gate, _, st_gate = task.step(stand_raw)
    assert bool(done_gate.any()) is False
    # Entering in_stand_mode unlocks full r_clean_bonus (~+28.5 - 0.20 bridge = +28.3) over ~in_stand_mode
    assert float(rew_gate[0] - rew_gate[1]) > 24.0
    # Quiet pre-stand (standing still to enter stand mode) strictly beats vibrating upright
    assert float(rew_gate[1] - rew_gate[2]) > 5.0
    # Upright jitter slope matches -1.50 * (0.80 - 0.45) = -0.525 between Env 2 and Env 3
    assert float(rew_gate[2] - rew_gate[3]) == pytest.approx(1.50 * (0.80 - 0.45), abs=5e-3)
    assert float(st_gate["upright_jitter_rate_mean"].mean().item()) == pytest.approx(0.50)

    # 2. Two-phase kipup_tol (age < 10 keeps 0.042; age >= 10 tightens to 0.024) + kipup_soft_ex > 0.012
    assert KIPUP_SOFT_EX_THRESH_RAD == pytest.approx(0.012)
    zero_act = torch.zeros((4, V3_N_JOINTS), dtype=torch.float32)
    tgt0 = task.actions(zero_act, task.observe()["actor"]).detach()
    _set_clean_upright()
    task.age[0] = 5   # < 10 -> tol=0.042, rom=0.030 must NOT terminate
    task.age[1] = 10  # >= 10 -> tol=0.024, rom=0.030 MUST terminate
    task.age[2] = 20  # >= 10 -> rom=0.018 > 0.012 soft pushback without terminating
    task.age[3] = 20  # >= 10 -> rom=0.010 <= 0.012 no soft pushback
    world.rom_excess_sub[0, :] = 0.030
    world.rom_excess_sub[1, :] = 0.030
    world.rom_excess_sub[2, :] = 0.018
    world.rom_excess_sub[3, :] = 0.010
    _, _, rew_kr, done_kr, _, _ = task.step(zero_act)
    assert bool(done_kr[0]) is False
    assert bool(done_kr[1]) is True and float(rew_kr[1]) == 0.0
    assert bool(done_kr[2]) is False and bool(done_kr[3]) is False
    assert float(rew_kr[3]) > float(rew_kr[2]) > 0.0

    # 3. Prone & right early-tick (age < 40) target-margin pushback is strictly stronger than supine
    _set_clean_upright()
    task.age[:] = 10
    task.env_fam_id[0] = POSE_FAMILIES.index("supine")
    task.env_fam_id[1] = POSE_FAMILIES.index("prone")
    task.env_fam_id[2] = POSE_FAMILIES.index("right")
    task.env_fam_id[3] = POSE_FAMILIES.index("left")
    mid_tgt = 0.5 * (task.hard_lo + task.hard_hi)
    mid_tgt[5] = 0.0
    mid_enc = task.actions.encode(mid_tgt[None, :]).clamp(-0.98, 0.98)
    stop_raw = torch.atanh(mid_enc) / 0.28
    stop_raw[:, 6:18] = 20.0
    raw_stop = stop_raw.repeat(4, 1)
    tgt_stop = task.actions(raw_stop, task.observe()["actor"]).detach()
    task.last_target.copy_(tgt_stop)
    task.prev_target_delta.zero_()
    _, _, rew_pr, _, _, _ = task.step(raw_stop)
    assert float(rew_pr[0]) > float(rew_pr[1]) > 0.0
    assert float(rew_pr[0]) > float(rew_pr[2]) > 0.0
    assert float(rew_pr[1]) == pytest.approx(float(rew_pr[2]), abs=1e-5)

    # 4. Cliff-4 tightened 0.18 m drift radius vs flat 0.24 m + cliff-4 & hard-pose mining oversampling
    assert CLIFF4_DRIFT_FREE_RADIUS_M == pytest.approx(0.18)
    _set_clean_upright()
    task.env_cat_id[0] = V3_TERRAIN_CATEGORIES.index("flat_micro")
    task.env_cat_id[1] = V3_TERRAIN_CATEGORIES.index("stepping_stones_beams")
    task.env_cat_id[2] = V3_TERRAIN_CATEGORIES.index("slopes_multi")
    task.env_cat_id[3] = V3_TERRAIN_CATEGORIES.index("rough_cobbles")
    # 0.22 m drift is inside flat 0.24 m free radius but outside cliff-4 0.18 m radius
    world.qpos[:, 0] = 0.22
    world.torso_com[:, 0] = 0.22
    world.foot_pos[:, :, 0] = 0.22
    task.prev_com.copy_(world.torso_com)
    task.last_target.copy_(tgt0)
    task.prev_target_delta.zero_()
    _, _, rew_c4, _, _, _ = task.step(zero_act)
    assert float(rew_c4[0]) > float(rew_c4[1]) > 0.0
    assert float(rew_c4[0]) > float(rew_c4[2]) > 0.0
    assert float(rew_c4[0]) > float(rew_c4[3]) > 0.0

    # Verify polish_sampling_probs oversamples cliff-4 tiles & prone/right/left poses under uniform EMA
    s11_fix = v3_artifacts_root() / "standup" / "standup_fixtures_v3_s11.npz"
    bank_path = s11_fix if s11_fix.is_file() else fix_path
    task_mine = V3HostStandupTask(world, fixtures_path=bank_path, polish_mode=True, disable_pull=True, seed=17)
    task_mine.cat_fam_ema.fill_(0.50)
    probs_t3 = task_mine.polish_sampling_probs(0, 3)
    assert float(probs_t3.sum().item()) == pytest.approx(1.0, abs=1e-5)
    pool_t3 = task_mine.idx_table[0][3]
    pool_cats = task_mine.fix_tile_idx[pool_t3]
    pool_fams = task_mine.fix_family_id[pool_t3]
    cliff4_ids = {V3_TERRAIN_CATEGORIES.index(c) for c in CLIFF4_CATEGORIES}
    cat_prob = {
        cid: float(probs_t3[pool_cats == cid].sum().item())
        for cid in range(len(V3_TERRAIN_CATEGORIES))
        if bool((pool_cats == cid).any())
    }
    cliff4_mean_p = sum(cat_prob[c] for c in cliff4_ids if c in cat_prob) / max(1, sum(c in cat_prob for c in cliff4_ids))
    other_ids = [c for c in cat_prob if c not in cliff4_ids]
    other_mean_p = sum(cat_prob[c] for c in other_ids) / max(1, len(other_ids))
    assert cliff4_mean_p > 1.65 * other_mean_p

    fam_prob = {
        POSE_FAMILIES[fid]: float(probs_t3[pool_fams == fid].sum().item())
        for fid in range(len(POSE_FAMILIES))
        if bool((pool_fams == fid).any())
    }
    assert fam_prob["prone"] > 1.50 * fam_prob["supine"]
    assert fam_prob["right"] > 1.35 * fam_prob["supine"]
    assert fam_prob["left"] > 1.25 * fam_prob["supine"]

    # 5. Verify live host_v3_s11/best_resume.pt warm-start preserves unfrozen w0[:, 270:458] bit-exact
    s11_best = v3_artifacts_root() / "standup" / "host_v3_s11" / "best_resume.pt"
    if s11_best.is_file():
        class _ShapeTask:
            def __init__(self, num_envs: int = 4) -> None:
                self.world = SimpleNamespace(num_envs=num_envs, device="cpu")
                self.num_envs = num_envs

            def observe(self) -> TensorDict:
                return TensorDict(
                    {
                        "actor": torch.zeros((self.num_envs, V3_OBS_DIM), dtype=torch.float32),
                        "privileged": torch.zeros((self.num_envs, 243), dtype=torch.float32),
                    },
                    batch_size=[self.num_envs],
                )

        cfg = V3PPOConfig(
            total_updates=2,
            horizon=4,
            seed=112,
            device="cpu",
            skill="standup",
            hidden_dims=(512, 384, 256),
            activation="elu",
            obs_normalization=True,
            init_std=0.036,
            min_std=0.015,
            max_std=0.09,
            actor_scan_init_scale=None,
            actor_scan_weight_decay=1e-4,
            freeze_actor_extero=False,
            critic_warmup_updates=2,
            watchdog_enabled=False,
        )
        raw_ckpt = torch.load(s11_best, map_location="cpu", weights_only=False)
        raw_sd = raw_ckpt["ppo"]["actor_state_dict"]
        raw_w0 = next(
            v
            for k, v in raw_sd.items()
            if isinstance(v, torch.Tensor) and "mlp" in k and v.ndim == 2 and v.shape[1] == V3_OBS_DIM
        )
        ppo_s12 = build_v3_ppo(_ShapeTask(), cfg)
        load_v3_weights(ppo_s12, s11_best, init_std=0.036, actor_scan_init_scale=None, freeze_actor_extero=False)
        lin_s12 = next(
            m for m in ppo_s12.actor.mlp.modules() if isinstance(m, torch.nn.Linear) and int(m.in_features) == V3_OBS_DIM
        )
        assert bool(lin_s12.weight.requires_grad) is True
        ex_loaded = lin_s12.weight.detach()[:, V3_EXTERO_AND_SCAN_SLICE]
        ex_raw = raw_w0.detach()[:, V3_EXTERO_AND_SCAN_SLICE]
        assert float((ex_loaded - ex_raw).abs().max().item()) == 0.0
        assert float(ex_loaded.norm().item()) > 3.0
        assert float(ppo_s12.actor.distribution.log_std_param.detach().exp().mean().item()) == pytest.approx(0.036, abs=1e-5)


def test_standup_belly_sit_exploit_closure_and_kipup_reg_floor(tmp_path: Path) -> None:
    """Verify belly-sit loophole closure (up=0.90, com_h=0.20, other_force=118N, age=150) & kip-up reg floor."""
    from experiments.goose_v03_ppo.v3.standup.fixtures import generate_standup_fixtures

    fix_path = tmp_path / "belly_sit_smoke.npz"
    generate_standup_fixtures(fix_path, seed=17, fast_smoke=True, workers=1, variant="r2")

    spec = spec_for("light", load_model("light"))

    class _MockWorld:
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

    world = _MockWorld(num_envs=4)
    task = V3HostStandupTask(
        world,
        fixtures_path=fix_path,
        polish_mode=False,
        use_dual_critic=True,
        dual_critic_reg_weight=0.20,
        disable_pull=True,
        seed=17,
    )
    task.set_progress(1.0)
    task.curr_level = 0.0
    task.tier_stand_ema.zero_()
    task.tier_up85_ema.zero_()
    task.hb_unloaded[:] = True
    task.passive_free[:] = True
    task.init_excess[:] = 0.0
    task.init_xy[:] = 0.0
    task.age[:] = 150
    task.best_com_h[:] = 0.35
    task.best_up[:] = 1.0
    world.qpos[:, :2] = 0.0
    world.qpos[:, 2] = 0.012
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.raw_height_scan[:] = -0.012  # floor_z == 0.0
    world.qvel[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.rom_excess_sub[:] = 0.0
    world.self_pen_sub[:] = 0.0
    world.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)

    # Env 0: Belly-sit exploit (up=0.90, com_h=0.20, other_force=118 N, age=150, qd=0)
    task.in_stand_mode[0] = False
    world.torso_rot[0, 2, 2] = 0.90
    world.torso_com[0, 2] = 0.20
    world.torso_xipos[0, 2] = 0.20
    world.torso_xipos_z_sub[0, :] = 0.20
    world.other_force_sub[0, :] = 118.0
    world.foot_load_sub[0, :, :] = 10.0
    world.foot_normal_sub[0, :, :] = 10.0

    # Env 1: Clean upright standing on_feet_only (up=0.98, com_h=0.32, other_force=0 N)
    task.in_stand_mode[1] = True
    world.torso_rot[1, 2, 2] = 0.98
    world.torso_com[1, 2] = 0.32
    world.torso_xipos[1, 2] = 0.32
    world.torso_xipos_z_sub[1, :] = 0.32
    world.other_force_sub[1, :] = 0.0
    world.foot_load_sub[1, :, :] = 60.0
    world.foot_normal_sub[1, :, :] = 60.0

    # Env 2 (kip-up) vs Env 3 (in_stand_mode): same large ROM+SP spike -> Env 2 rew_reg floored at -1.25, Env 3 unclipped < -2.0
    task.in_stand_mode[2] = False
    task.in_stand_mode[3] = True
    world.torso_com[2:, 2] = 0.30
    world.torso_xipos[2:, 2] = 0.30
    world.torso_xipos_z_sub[2:, :] = 0.30
    world.other_force_sub[2:, :] = 0.0
    world.rom_excess_sub[2:, :] = 0.30
    world.self_pen_sub[2:, :] = -0.02
    task.prev_com.copy_(world.torso_com)

    _, _, rew, _, _, stats = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    # Belly-sit Env 0 triggers stuck_on_floor & stagnant -> negative rew_task and strictly beaten by standing Env 1!
    assert float(stats["rew_task"][0].item()) <= -0.45 + 1e-5, f"Belly-sit must lose stuck_on_floor+stagnant: {stats['rew_task'][0]}"
    assert float(rew[1].item()) > float(rew[0].item()) + 4.0, f"Standing ({rew[1]:.2f}) must crush belly-sit ({rew[0]:.2f})"
    # Kip-up reg floor >= -1.25 vs unclipped stand-mode reg < -2.0
    assert float(stats["rew_reg"][2].item()) >= -1.25 - 1e-5, f"Kip-up rew_reg must be floored at -1.25: {stats['rew_reg'][2]}"
    assert float(stats["rew_reg"][3].item()) < -2.0, f"Stand-mode rew_reg should remain unclipped: {stats['rew_reg'][3]}"
    # Forced progress curriculum cap stays <= 0.35 when tier EMAs are 0
    assert float(task.curr_level) <= 0.35 + 1e-6


def test_r3e_slope15_wide_fixtures_and_slope_polish_task(tmp_path: Path) -> None:
    from .terrain_arena import SLOPE_15DEG_WIDE_ARENA_CENTER_XY, build_v3_arena_model

    cats = V3_TERRAIN_CATEGORIES + ("slope_15deg_wide",)
    model, layout = build_v3_arena_model("light", categories=cats, seed=17)
    assert "slope_15deg_wide" in layout.tile_by_id
    tile = layout.tile_by_id["slope_15deg_wide"]
    assert tile.center_xy == SLOPE_15DEG_WIDE_ARENA_CENTER_XY
    assert tile.category == "slopes_multi"
    assert model.nhfield == 0

    fix_path = tmp_path / "fixtures_r3e_smoke.npz"
    out_fix = generate_standup_fixtures(fix_path, seed=17, fast_smoke=True, workers=1, variant="r3e")
    assert out_fix.is_file()
    bank = load_standup_fixtures(out_fix)
    assert str(bank["variant"]) == "r3e"
    assert len(bank["categories"]) == 13
    assert bank["categories"][12] == "slope_15deg_wide"
    n_slope15 = int(np.sum(bank["tile_idx"] == 12))
    assert n_slope15 >= 1, f"Expected settled slope_15deg_wide fixtures in fast_smoke, got {n_slope15}"

    class _MockWorld13:
        def __init__(self, num_envs: int = 4) -> None:
            self.device = "cpu"
            self.num_envs = num_envs
            self.mass = "light"
            self.spec = spec_for("light", load_model("light"))
            self.layout = layout
            self.qpos = torch.zeros((num_envs, 27), dtype=torch.float32)
            self.qpos[:, 3] = 1.0
            self.qvel = torch.zeros((num_envs, 26), dtype=torch.float32)
            self.torso_com = torch.zeros((num_envs, 3), dtype=torch.float32)
            self.torso_xipos = torch.zeros((num_envs, 3), dtype=torch.float32)
            self.torso_rot = torch.eye(3).unsqueeze(0).repeat(num_envs, 1, 1)
            self.foot_pos = torch.zeros((num_envs, 2, 3), dtype=torch.float32)
            self.foot_up = torch.ones((num_envs, 2), dtype=torch.float32)
            self.foot_load_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.foot_normal_sub = torch.full((num_envs, 2, 2), 60.0, dtype=torch.float32)
            self.head_bill_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.other_force_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.self_pen_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.rom_excess_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.torso_xipos_z_sub = torch.full((num_envs, 2), 0.32, dtype=torch.float32)
            self.head_z_sub = torch.full((num_envs, 2), 0.50, dtype=torch.float32)
            self.pos_power_sub = torch.zeros((num_envs, 2), dtype=torch.float32)
            self.raw_height_scan = torch.zeros((num_envs, V3_HEIGHT_SCAN_DIM), dtype=torch.float32)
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

    world = _MockWorld13(num_envs=4)
    task = V3HostStandupTask(
        world,
        fixtures_path=fix_path,
        episode_s=14.0,
        slope_polish=True,
        use_dual_critic=True,
        disable_pull=True,
        seed=17,
    )
    assert task.num_cats == 13
    assert task.slope15_wide_cat_id == 12
    assert task.episode_ticks == 700
    # Verify offset for slope_15deg_wide is 0 when running in the 13-tile arena
    assert torch.allclose(task.cat_offset_xy[12], torch.zeros(2))
    # Verify slope_polish keeps command mode strictly [0, 0, 1] even when in_stand_mode is True
    task.in_stand_mode[:] = True
    task._update_command(torch.ones(4, dtype=torch.bool))
    assert torch.allclose(task.command[:, 11:14], torch.tensor([[0.0, 0.0, 1.0]]).expand(4, 3))
    # Verify slope_polish allows stand_tick_ok even when neck is folded (upper_unfold_ok=False)
    task.in_stand_mode[:] = False
    task.stand_stable_ticks[:] = STAND_STABLE_TICKS - 1
    world.qpos[:, 2] = 0.012
    world.qpos[:, task.qadr] = task.stand_ref_q[None, :]
    world.qpos[:, task.qadr[1]] = 0.85  # folded neck
    world.qpos[:, task.qadr[3]] = -1.20
    world.raw_height_scan[:] = -0.012
    world.qvel[:] = 0.0
    world.torso_rot[:] = torch.eye(3).unsqueeze(0).repeat(4, 1, 1)
    world.torso_com[:, 2] = 0.32
    world.torso_xipos[:, 2] = 0.32
    world.torso_xipos_z_sub[:] = 0.32
    world.other_force_sub[:] = 0.0
    world.head_bill_force_sub[:] = 0.0
    world.foot_load_sub[:] = 60.0
    world.foot_normal_sub[:] = 60.0
    task.env_cat_id[0] = 12  # ensure slope_15deg_wide branch is exercised
    obs, _, rew, _, _, stats = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
    assert bool(torch.isfinite(obs["actor"]).all())
    assert bool(torch.isfinite(rew).all())
    assert bool(task.in_stand_mode.all()), "slope_polish must enter in_stand_mode even with folded neck"
    assert torch.allclose(task.command[:, 11:14], torch.tensor([[0.0, 0.0, 1.0]]).expand(4, 3))
    assert "tile_slope_15deg_wide_stand_mean" in stats
