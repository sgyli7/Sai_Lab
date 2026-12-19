"""Unit tests for V2-to-V3 Locomotion stately big-stride BC warmstart & CPU refinement."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from tensordict import TensorDict
import torch

from experiments.goose_v03_ppo.plant import load_model, spec_for
from experiments.goose_v03_ppo.v3.abi import (
    V3_BEAK_AXIS,
    V3_COMMAND_SLICE,
    V3_EXTERO_AND_SCAN_SLICE,
    V3_EXTERO_VALID_SLICE,
    V3_FRAME_DIM,
    V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_NX,
    V3_HEIGHT_SCAN_NY,
    V3_HEIGHT_SCAN_SLICE,
    V3_HISTORY,
    V3_N_JOINTS,
    V3_OBS_DIM,
    V3_PROPRIO_DIM,
    V3UnifiedTargets,
)
from experiments.goose_v03_ppo.v3.common.ppo_v3 import (
    V3PPOConfig,
    V3PerceptiveConvActor,
    build_v3_ppo,
    load_v3_weights,
)
from experiments.goose_v03_ppo.v3.locomotion.task import (
    LOCO_ACTION_GAIN,
    LOCO_KNEE_BEND,
    LOCO_PHASE_HZ,
    LOCO_PRIVILEGED_DIM,
    locomotion_symmetry_augment,
)
from experiments.goose_v03_ppo.v3.locomotion.warmstart import (
    _DEFAULT_DEMO_TILES,
    V3CPULocoVectorWorld,
    _WarmstartLocoTask,
    _build_fast_height_scanner,
    _sample_rollout_specs,
    _v2_walk_command,
    build_parser,
    collect_v3_loco_teacher_demos,
    default_omni_teacher_onnx,
    default_teacher_onnx,
    initialize_actor_extero_columns,
    refine_v3_loco_warmstart_cpu,
    train_v3_loco_bc_warmstart,
)
from experiments.goose_v03_ppo.v3.terrain_arena import V3CPUTerrainWorld


def test_default_teacher_and_command_sampling_contract() -> None:
    teacher = default_teacher_onnx()
    assert teacher.name == "actor.onnx"
    assert "goose_v03r3_ppo_v2_20261211" in str(teacher)
    assert teacher.is_file(), f"Expected frozen V2 walk teacher at {teacher}"

    cmd_st = _v2_walk_command("stand", vx=0.5, vy=0.2, vyaw=0.4, upper_6dof=(0.1, 0.0, 0.0, 0.0, 0.0, -0.5))
    assert float(cmd_st[0]) == 1.0 and float(cmd_st[1]) == 0.0
    assert float(cmd_st[15]) == 0.0  # beak strictly quiet

    cmd_vel = _v2_walk_command("locomotion", vx=0.65, vy=-0.15, vyaw=0.35, upper_6dof=(0.0, 0.1, 0.0, 0.0, 0.0, -0.4))
    assert float(cmd_vel[1]) == 1.0
    assert math.isclose(float(cmd_vel[5]), 0.65, abs_tol=1e-6)
    assert math.isclose(float(cmd_vel[6]), -0.15, abs_tol=1e-6)
    assert math.isclose(float(cmd_vel[7]), 0.35, abs_tol=1e-6)
    assert float(cmd_vel[15]) == 0.0

    assert _DEFAULT_DEMO_TILES == ("flat", "flat_micro", "open_rough_flat", "friction_compliance")
    parsed = build_parser().parse_args([])
    assert math.isclose(parsed.v2_vx_scale, 1.35, abs_tol=1e-9)

    specs = _sample_rollout_specs(32, seed=23, ticks_per_episode=180)
    assert len(specs) == 32
    fwd_vxs = [
        seg["vx"]
        for sp in specs
        for seg in sp["segments"]
        if seg["mode"] == "locomotion" and seg["vx"] >= 0.22
    ]
    all_vxs = [seg["vx"] for sp in specs for seg in sp["segments"] if seg["mode"] == "locomotion"]
    assert len(fwd_vxs) >= 16
    assert min(fwd_vxs) >= 0.22 and max(all_vxs) <= 0.60 + 1e-6  # pure V2 walk: zero sprint contamination!
    assert any(seg["mode"] == "stand" for sp in specs for seg in sp["segments"])
    assert any(abs(seg["vy"]) > 0.10 for sp in specs for seg in sp["segments"])
    assert any(abs(seg["vyaw"]) > 0.20 for sp in specs for seg in sp["segments"])
    for sp in specs:
        for seg in sp["segments"]:
            assert float(seg["upper_amp"][5]) == 0.0


def test_loco_bc_collect_train_ppo_load_extero_and_cpu_refine_smoke(tmp_path: Path) -> None:
    teacher = default_teacher_onnx()
    assert teacher.is_file()

    bc_npz = tmp_path / "bc_smoke.npz"
    coll = collect_v3_loco_teacher_demos(
        teacher,
        bc_npz,
        n_episodes=4,
        ticks_per_episode=70,
        action_gain=LOCO_ACTION_GAIN,
        knee_bend=LOCO_KNEE_BEND,
        phase_hz=LOCO_PHASE_HZ,
        tiles=("flat",),
        masses=("light",),
        mirror_augment=True,
        workers=1,
        seed=19,
    )
    assert bc_npz.is_file()
    assert coll["obs_dim"] == V3_OBS_DIM
    assert coll["samples"] >= 100

    with np.load(bc_npz, allow_pickle=False) as src:
        obs_np = src["obs"]
        tgt_np = src["tgt"]
    assert obs_np.shape[1] == V3_OBS_DIM
    assert tgt_np.shape[1] == V3_N_JOINTS
    assert np.isfinite(obs_np).all() and np.isfinite(tgt_np).all()
    assert float(np.max(np.abs(tgt_np[:, V3_BEAK_AXIS]))) == 0.0

    # Verify extero_valid has both 0 and 1, with blind scans strictly zeroed
    ev = obs_np[:, V3_EXTERO_VALID_SLICE.start]
    assert np.any(ev < 0.5) and np.any(ev > 0.5)
    assert float(np.max(np.abs(obs_np[ev < 0.5, V3_HEIGHT_SCAN_SLICE]))) == 0.0
    assert float(np.max(np.abs(obs_np[ev > 0.5, V3_HEIGHT_SCAN_SLICE]))) > 0.0

    # Verify unit-circle gait clock across all 4 history frames
    for f in range(V3_HISTORY):
        c0 = f * V3_FRAME_DIM + 60
        norms = np.hypot(obs_np[:, c0], obs_np[:, c0 + 1])
        assert np.allclose(norms, 1.0, atol=1e-4)

    # Train Stage-1 BC actor and verify extero initialization + ppo_v3 loading + ONNX parity
    bc_dir = tmp_path / "bc_out"
    bc_res = train_v3_loco_bc_warmstart(
        bc_npz,
        bc_dir,
        action_gain=LOCO_ACTION_GAIN,
        knee_bend=LOCO_KNEE_BEND,
        phase_hz=LOCO_PHASE_HZ,
        init_std=0.08,
        extero_init_scale=0.06,
        epochs=2,
        batch_size=128,
        lr=1e-3,
        seed=19,
        device="cpu",
        save_as_final=True,
    )
    init_ckpt = Path(bc_res["ckpt_path"])
    onnx_path = Path(bc_res["onnx_path"])
    assert init_ckpt.is_file() and onnx_path.is_file()
    assert bc_res["extero_weight_std"] > 1e-4
    assert bc_res["extero_weight_max_abs"] > 1e-3
    assert bc_res["extero_scan_y_sym_max_diff"] < 1e-6
    assert bc_res["max_beak_abs"] == 0.0

    # Verify strict loadability into v3/common/ppo_v3.py
    sample_td = TensorDict(
        {
            "actor": torch.zeros((4, V3_OBS_DIM), dtype=torch.float32),
            "privileged": torch.zeros((4, LOCO_PRIVILEGED_DIM), dtype=torch.float32),
        },
        batch_size=[4],
    )
    cfg = V3PPOConfig(
        total_updates=2,
        horizon=4,
        seed=19,
        device="cpu",
        skill="locomotion",
        hidden_dims=(512, 384, 256),
        activation="elu",
        obs_normalization=True,
        init_std=0.10,
        min_std=0.025,
        max_std=0.30,
        actor_scan_init_scale=None,
        freeze_actor_extero=False,
        watchdog_enabled=False,
    )
    ppo = build_v3_ppo(None, cfg, sample_td)
    load_v3_weights(ppo, init_ckpt, init_std=0.10, actor_scan_init_scale=None, freeze_actor_extero=False)

    w0 = ppo.actor.mlp[0].weight.detach()
    assert float(w0[:, V3_EXTERO_AND_SCAN_SLICE].abs().max()) > 1e-3
    assert float(w0[:, V3_EXTERO_AND_SCAN_SLICE].std()) > 1e-4
    # Re-initializing extero columns keeps proprio columns bit-identical and scan weights Y-symmetric
    prop_before = w0[:, : V3_EXTERO_AND_SCAN_SLICE.start].clone()
    st = initialize_actor_extero_columns(ppo.actor, scale=0.07, seed=41)
    assert st["extero_weight_std"] > 1e-4
    w0_after = ppo.actor.mlp[0].weight.detach()
    assert torch.equal(w0_after[:, : V3_EXTERO_AND_SCAN_SLICE.start], prop_before)
    scan_w = w0_after[:, V3_HEIGHT_SCAN_SLICE].reshape(-1, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY)
    assert torch.allclose(scan_w, scan_w.flip(-1), atol=1e-6)

    # Verify ONNX inference, hard-limit safety, quiet beak, and small non-zero perceptive sensitivity
    spec = spec_for("light", load_model("light"))
    umap = V3UnifiedTargets(spec, action_gain=LOCO_ACTION_GAIN, knee_bend=LOCO_KNEE_BEND)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    probe_perc = obs_np[ev > 0.5][:8].copy()
    probe_perc[:, V3_HEIGHT_SCAN_SLICE] = np.clip(probe_perc[:, V3_HEIGHT_SCAN_SLICE] + 0.15, -1.0, 0.6)
    probe_blind = probe_perc.copy()
    probe_blind[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0
    y_perc = sess.run(["targets"], {in_name: probe_perc})[0]
    y_blind = sess.run(["targets"], {in_name: probe_blind})[0]
    assert y_perc.shape == (probe_perc.shape[0], V3_N_JOINTS)
    assert np.isfinite(y_perc).all() and np.isfinite(y_blind).all()
    assert np.all(y_perc >= umap.hard_lo.numpy() - 1e-6)
    assert np.all(y_perc <= umap.hard_hi.numpy() + 1e-6)
    assert float(np.max(np.abs(y_perc[:, V3_BEAK_AXIS]))) == 0.0
    pb_diff = float(np.max(np.abs(y_perc - y_blind)))
    assert 1e-6 < pb_diff < 0.20, f"Unexpected perceptive vs blind diff: {pb_diff}"

    # Smoke-test V3CPULocoVectorWorld (with >=4 envs so same-mass envs verify zero MjData aliasing) + _WarmstartLocoTask
    world = V3CPULocoVectorWorld(4, workers=0, seed=19)
    try:
        task = _WarmstartLocoTask(world, episode_s=2.0, seed=19)
        assert len({id(w) for w in world._local_worlds}) == 4, "Each env must own an isolated V3CPUTerrainWorld instance"
        ob0 = task.observe()
        assert tuple(ob0["actor"].shape) == (4, V3_OBS_DIM)
        assert tuple(ob0["privileged"].shape) == (4, LOCO_PRIVILEGED_DIM)
        ob1, term1, rew1, _, _, stats1 = task.step(torch.zeros((4, V3_N_JOINTS), dtype=torch.float32))
        assert torch.isfinite(ob1["actor"]).all() and torch.isfinite(term1["privileged"]).all()
        assert torch.isfinite(rew1).all()
        assert int(stats1["overflow_faults"].item()) == 0
    finally:
        world.close()

    ref_dir = tmp_path / "refined_out"
    ref_res = refine_v3_loco_warmstart_cpu(
        init_ckpt,
        ref_dir,
        num_envs=2,
        workers=0,
        updates=2,
        horizon=4,
        critic_warmup=1,
        action_gain=LOCO_ACTION_GAIN,
        knee_bend=LOCO_KNEE_BEND,
        phase_hz=LOCO_PHASE_HZ,
        init_std=0.08,
        lr=1e-4,
        seed=19,
    )
    assert Path(ref_res["ckpt_path"]).is_file()
    assert Path(ref_res["onnx_path"]).is_file()
    assert ref_res["extero_weight_max_abs"] > 1e-6
    load_v3_weights(ppo, Path(ref_res["ckpt_path"]), init_std=0.10, actor_scan_init_scale=None, freeze_actor_extero=False)


def test_fast_height_scanner_matches_mj_ray() -> None:
    for tile_id in ("flat_micro", "slopes_multi", "friction_compliance"):
        w = V3CPUTerrainWorld(mass="light", tile_id=tile_id, hot=False, arena=False, seed=17)
        sc = _build_fast_height_scanner(w)
        q0 = w.data.qpos.copy()
        for dx, dy, yaw in ((0.0, 0.0, 0.0), (0.65, 0.15, 0.42), (1.35, -0.20, -0.35)):
            q = q0.copy()
            q[0] = dx
            q[1] = dy
            q[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
            w.reset(tile_id=tile_id, qpos=q, qvel=np.zeros(w.model.nv, dtype=np.float64))
            ref = w.query_height_scan(extero_valid=1.0).astype(np.float32)
            fast = sc()
            assert fast.shape == (V3_HEIGHT_SCAN_DIM,)
            assert np.allclose(fast, ref, atol=1e-5), f"{tile_id} max diff={float(np.max(np.abs(fast - ref)))}"


def test_loco_bc_perceptive_conv2d_blind_equiv_dual_teacher_crouch_and_symmetry_ppo(tmp_path: Path) -> None:
    teacher = default_teacher_onnx()
    omni = default_omni_teacher_onnx()
    assert teacher.is_file()
    assert omni is not None and omni.is_file()

    bc_npz = tmp_path / "bc_conv2d_omni.npz"
    coll = collect_v3_loco_teacher_demos(
        teacher,
        bc_npz,
        omni_teacher_onnx=omni,
        include_crouch_demos=True,
        n_episodes=8,
        ticks_per_episode=80,
        action_gain=LOCO_ACTION_GAIN,
        knee_bend=LOCO_KNEE_BEND,
        phase_hz=LOCO_PHASE_HZ,
        tiles=("flat",),
        masses=("light",),
        mirror_augment=True,
        workers=1,
        seed=29,
    )
    assert coll["include_crouch_demos"] is True
    assert coll["omni_teacher_onnx"] is not None
    with np.load(bc_npz, allow_pickle=False) as src:
        obs_np = src["obs"]
        tgt_np = src["tgt"]
    assert float(np.max(np.abs(tgt_np[:, V3_BEAK_AXIS]))) == 0.0
    # Verify standing crouch demos (< 0.29 m height command) are present
    h_cmds = obs_np[:, V3_COMMAND_SLICE.start + 3]
    assert float(np.min(h_cmds)) < 0.29, f"Expected crouch height demos < 0.29 m, got min={float(np.min(h_cmds))}"

    bc_dir = tmp_path / "bc_conv2d_out"
    res = train_v3_loco_bc_warmstart(
        bc_npz,
        bc_dir,
        arch="perceptive_conv2d",
        action_gain=LOCO_ACTION_GAIN,
        knee_bend=LOCO_KNEE_BEND,
        phase_hz=LOCO_PHASE_HZ,
        init_std=0.06,
        epochs=2,
        batch_size=128,
        lr=1e-3,
        seed=29,
        device="cpu",
        save_as_final=True,
    )
    assert res["arch"] == "perceptive_conv2d"
    assert res["max_beak_abs"] == 0.0
    assert res["extero_weight_max_abs"] == 0.0
    assert res["max_perc_vs_blind_diff_rad"] < 1e-6, "V3PerceptiveConvActor BC MUST preserve exact Blind == Perceptive at u=0!"
    assert res["conv_encoder_weight_std"] > 1e-3

    # Verify strict loadability into V3PerceptiveConvActor PPO with use_symmetry=True & proprio-only 256-D normalizer
    sample_td = TensorDict(
        {
            "actor": torch.zeros((4, V3_OBS_DIM), dtype=torch.float32),
            "privileged": torch.zeros((4, LOCO_PRIVILEGED_DIM), dtype=torch.float32),
        },
        batch_size=[4],
    )
    ppo = build_v3_ppo(
        None,
        V3PPOConfig(
            total_updates=2,
            horizon=4,
            seed=29,
            device="cpu",
            skill="locomotion",
            arch="perceptive_conv2d",
            init_std=0.06,
            min_std=0.020,
            max_std=0.14,
            actor_scan_init_scale=None,
            use_symmetry=True,
            watchdog_enabled=False,
        ),
        sample_td,
        symmetry_fn=locomotion_symmetry_augment,
    )
    assert isinstance(ppo.actor, V3PerceptiveConvActor)
    load_v3_weights(ppo, Path(res["ckpt_path"]), init_std=0.06, actor_scan_init_scale=None, freeze_actor_extero=False)
    assert int(ppo.actor.obs_normalizer._std.shape[-1]) == V3_PROPRIO_DIM
    assert float(ppo.actor.extero_proj.weight.abs().max().item()) == 0.0
    assert ppo.actor.extero_proj.weight.requires_grad is True

    # Verify exported ONNX satisfies Perceptive == Blind < 1e-6 & quiet beak == 0.0
    sess = ort.InferenceSession(res["onnx_path"], providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    probe_p = obs_np[:8].copy()
    probe_p[:, V3_EXTERO_VALID_SLICE.start] = 1.0
    probe_p[:, V3_HEIGHT_SCAN_SLICE] = 0.25
    probe_b = probe_p.copy()
    probe_b[:, V3_EXTERO_AND_SCAN_SLICE] = 0.0
    y_p = sess.run(["targets"], {in_name: probe_p})[0]
    y_b = sess.run(["targets"], {in_name: probe_b})[0]
    assert float(np.max(np.abs(y_p - y_b))) < 1e-6
    assert float(np.max(np.abs(y_p[:, V3_BEAK_AXIS]))) == 0.0

