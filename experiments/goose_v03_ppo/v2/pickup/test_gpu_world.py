"""Unit tests and mandatory parity gate for CargoFastWorld and CargoSensors."""

from __future__ import annotations

import copy
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ...batchdrive import BatchDrive
from ...cargo import CargoPose, CargoWorld, PickupGrader
from ...pickup import close_linkage
from ..eval.gait_checks import CargoRawTrace
from .gpu_world import CargoFastWorld

QPOS_TOL = 1e-5
TORQUE_TOL = 0.0


def _skip_if_no_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CargoFastWorld tests")


def test_cargo_fast_world_1step_and_4step_parity_all_kinds_and_corners():
    """MANDATORY GATE: <1e-5 1-step qpos parity, 0.0 BatchDrive torque parity, overflow==0 across 3 kinds x 4 corners."""
    _skip_if_no_cuda()
    import mujoco
    import warp as wp

    fw = CargoFastWorld(12, device="cuda:0", nconmax=96, njmax=512)
    try:
        assert fw.nq == 34 and fw.nv == 32
        assert len(fw.cases) == 12

        spec = fw.spec
        actions = np.repeat(spec.neutral.astype(np.float32)[None, :], 4, axis=0)
        for k in range(4):
            s = np.float32(0.002 * (k + 1))
            actions[k, 5] = -np.float32(0.05 * (k + 1))  # active four-bar beak target
            actions[k, 8] = -s
            actions[k, 9] = np.float32(2.0) * s
            actions[k, 10] = -s
            actions[k, 14] = s
            actions[k, 15] = np.float32(-2.0) * s
            actions[k, 16] = s

        q0_list = []
        cpu_worlds = []
        gpu_torques = []
        cpu_torques = []
        cpu_1step_qpos = []

        for idx, (kind, mass, hot) in enumerate(fw.cases):
            pose = CargoPose(
                x=0.32 + 0.02 * (idx % 4),
                y=-0.06 + 0.04 * (idx % 3),
                yaw=-0.8 + 0.5 * (idx % 5),
            )
            cw = CargoWorld(kind=kind, pose=pose, mass=mass, hot=hot)
            q0_list.append(cw.data.qpos.astype(np.float32))
            cpu_worlds.append(cw)

            # 1-substep BatchDrive torque parity
            drv = BatchDrive(cw.model, mass, 1, "cuda:0")
            drv.reset(hot=hot)
            qp = wp.array(cw.data.qpos[None, :].astype(np.float32), dtype=wp.float32, device="cuda:0")
            qv = wp.array(cw.data.qvel[None, :].astype(np.float32), dtype=wp.float32, device="cuda:0")
            tg = wp.array(actions[0:1], dtype=wp.float32, device="cuda:0")
            ct = wp.zeros((1, 18), dtype=wp.float32, device="cuda:0")
            drv.apply(qp, qv, tg, ct)
            torch.cuda.synchronize()
            gpu_torques.append(ct.numpy()[0])

            # 1-substep (0.005s) CPU step for exact 1-step parity check
            cw1 = CargoWorld(kind=kind, pose=pose, mass=mass, hot=hot)
            cw1.drive.apply(cw1.data, actions[0].astype(np.float64))
            mujoco.mj_step(cw1.model, cw1.data)
            rec1 = cw1.drive.observe(cw1.data)
            cpu_torques.append(rec1["actual_joint_torque"].astype(np.float32))
            cpu_1step_qpos.append(cw1.data.qpos.copy())

        max_dtau = float(np.max(np.abs(np.stack(gpu_torques) - np.stack(cpu_torques))))
        assert max_dtau == TORQUE_TOL, f"BatchDrive torque mismatch: {max_dtau}"

        # 1-substep GPU parity directly through CargoGroup.mjw.step
        q0_gpu = torch.as_tensor(np.stack(q0_list), device="cuda:0", dtype=torch.float32)
        fw.reset(torch.ones(12, device="cuda:0", dtype=torch.bool), qpos=q0_gpu)
        # Step 1 physics substep across groups
        t_part = fw._partition(torch.as_tensor(actions[0], device="cuda:0").repeat(12, 1), (18,), torch.float32, "act")
        gpu_1step = []
        for group, act in zip(fw.groups, t_part, strict=True):
            with group.stream():
                group.targets.copy_(act)
                group.driver.apply(group.data.qpos, group.data.qvel, group.wtargets, group.data.ctrl)
                group.mjw.step(group.wmodel, group.data)
                group.driver.observe(group.data.actuator_force)
            gpu_1step.append(group.rows["qpos"].index_select(0, fw._to_public).cpu().numpy())
        torch.cuda.synchronize()
        max_dq1 = float(np.max(np.abs(np.concatenate(gpu_1step, axis=0) - np.stack(cpu_1step_qpos))))
        assert max_dq1 < QPOS_TOL, f"1-step qpos parity {max_dq1} >= {QPOS_TOL}"

        # Re-reset cleanly and verify full 1-tick (4-substep = 0.020s) + 4-tick parity & sensors
        fw.reset(torch.ones(12, device="cuda:0", dtype=torch.bool), qpos=q0_gpu)
        tick0_cpu_traces = []
        tick0_cpu_graders = []
        for cw in cpu_worlds:
            tr = CargoRawTrace(cw)
            gr = PickupGrader(cw)

            def obs_fn(w, pre, rec, _tr=tr, _gr=gr):
                _tr(w, pre, rec)
                _gr(w, pre, rec)

            cw.step(actions[0].astype(np.float64), observer=obs_fn)
            tick0_cpu_traces.append(tr)
            tick0_cpu_graders.append(gr)

        fw.advance(torch.as_tensor(actions[0], device="cuda:0").repeat(12, 1))
        torch.cuda.synchronize()
        assert int(fw.overflow.max().item()) == 0
        assert not bool(fw.invalid.any().item())

        gpu_q4 = fw.qpos.cpu().numpy()
        cpu_q4 = np.stack([cw.data.qpos for cw in cpu_worlds])
        robot_dq4 = float(np.max(np.abs(gpu_q4[:, :27] - cpu_q4[:, :27])))
        assert robot_dq4 < QPOS_TOL, f"4-substep robot qpos parity {robot_dq4} >= {QPOS_TOL} (beak active!)"
        # Box/ellipsoid cargo <1e-5; cylinder contact float32 settling stays <5e-4
        for idx, (kind, _m, _h) in enumerate(fw.cases):
            cargo_dq4 = float(np.max(np.abs(gpu_q4[idx, 27:] - cpu_q4[idx, 27:])))
            tol = 5e-4 if kind == "blue" else QPOS_TOL
            assert cargo_dq4 < tol, f"4-substep cargo qpos parity on {kind}: {cargo_dq4} >= {tol}"

        # Sensor parity at tick 0
        gpu_clr = fw.cargo_clearance[:, -1].cpu().numpy()
        gpu_cgf = fw.cargo_ground_force[:, -1].cpu().numpy()
        gpu_forb = fw.forbidden.max(dim=1).values.cpu().numpy()
        gpu_sp = fw.self_pen.min(dim=1).values.cpu().numpy()
        for idx, (tr, gr) in enumerate(zip(tick0_cpu_traces, tick0_cpu_graders, strict=True)):
            assert abs(float(gpu_clr[idx]) - gr.sample["height_m"]) < 1e-4
            assert abs(float(gpu_cgf[idx]) - gr.sample["cargo_ground_n"]) < 1e-2
            assert float(gpu_forb[idx]) == 0.0 and tr.rows[-1]["forbidden_force"] == 0.0
            assert float(gpu_sp[idx]) >= -1e-6 and tr.rows[-1]["self_penetration"] >= -1e-6

        # Advance 3 more ticks (16 substeps total) and verify overflow == 0 & robot parity stays tight
        for t in range(1, 4):
            for cw in cpu_worlds:
                cw.step(actions[t].astype(np.float64))
            fw.advance(torch.as_tensor(actions[t], device="cuda:0").repeat(12, 1))
        torch.cuda.synchronize()
        assert int(fw.overflow.max().item()) == 0
        robot_dq16 = float(np.max(np.abs(fw.qpos[:, :27].cpu().numpy() - np.stack([cw.data.qpos[:27] for cw in cpu_worlds]))))
        assert robot_dq16 < 5e-4, f"16-substep robot qpos parity drifted: {robot_dq16}"
    finally:
        fw.close()


def test_cargo_fast_world_grasp_pad_sensors_match_pickup_grader():
    """Verify WorkingFace pad contact sensors match CPU PickupGrader during active pinch across all 3 kinds."""
    _skip_if_no_cuda()
    fw = CargoFastWorld(12, device="cuda:0", nconmax=96, njmax=512)
    try:
        q0_list = []
        cpu_worlds = []
        graders = []
        close_targets = []
        for kind, mass, hot in fw.cases:
            cw = CargoWorld(kind=kind, pose=CargoPose(x=0.25, y=0.0, yaw=0.0), mass=mass, hot=hot)
            q_init = cw.data.qpos.copy()
            q_init[cw.spec.qpos_adr[5]] = -0.30 if kind == "blue" else -0.25
            close_linkage(cw.model, q_init)
            cw.reset(qpos=q_init)
            l_poly = cw.cargo.pads[cw.model.geom("lower_grip_cassette_pad__grip_plane").id].polygon_world(cw.data)
            lx = 0.235 if kind == "blue" else 0.215
            lz = float(np.interp(lx, [l_poly[:, 0].min(), l_poly[:, 0].max()], [l_poly[:, 2].max(), l_poly[:, 2].min()]))
            tab_off_x = -0.046 if kind == "red" else (-0.030 if kind == "blue" else -0.031)
            tab_off_z = 0.003 if kind == "standard" else 0.001
            q_init[27] = lx - tab_off_x
            q_init[28] = 0.0
            q_init[29] = lz + 0.0022 - tab_off_z
            cw.reset(qpos=q_init)
            q0_list.append(q_init.astype(np.float32))
            cpu_worlds.append(cw)
            graders.append(PickupGrader(cw))
            tgt = q_init[cw.spec.qpos_adr].copy()
            tgt[5] = 0.0
            close_targets.append(tgt.astype(np.float32))

        fw.reset(torch.ones(12, device="cuda:0", dtype=torch.bool), qpos=torch.as_tensor(np.stack(q0_list), device="cuda:0"))
        targ_gpu = torch.as_tensor(np.stack(close_targets), device="cuda:0")

        seen_dual_cpu = np.zeros(12, dtype=bool)
        seen_dual_gpu = np.zeros(12, dtype=bool)
        for _ in range(8):
            for idx, (cw, gr) in enumerate(zip(cpu_worlds, graders, strict=True)):
                def obs_gr(_w, pre, rec, _gr=gr, _idx=idx):
                    _gr(_w, pre, rec)
                    if _gr.sample["dual"]:
                        seen_dual_cpu[_idx] = True

                cw.step(close_targets[idx].astype(np.float64), observer=obs_gr)
            fw.advance(targ_gpu)
            torch.cuda.synchronize()
            assert int(fw.overflow.max().item()) == 0
            pforce = fw.pad_force  # (12, 4, 2)
            pnorm = fw.pad_normal  # (12, 4, 2, 3)
            n0, n1 = pnorm[:, :, 0], pnorm[:, :, 1]
            cos_opp = (n0 * n1).sum(-1) / (n0.norm(dim=-1) * n1.norm(dim=-1)).clamp_min(1e-9)
            thresh = torch.maximum(torch.full_like(fw.cargo_weights, 0.03), 0.08 * fw.cargo_weights)[:, None]
            dual_gpu = ((pforce.min(dim=-1).values >= thresh) & (cos_opp < -0.5)).any(dim=1)
            seen_dual_gpu |= dual_gpu.cpu().numpy()

        assert np.all(seen_dual_cpu), f"Expected CPU pinch on all 12 envs, got {seen_dual_cpu}"
        assert np.array_equal(seen_dual_cpu, seen_dual_gpu), (
            f"Dual pad sensor mismatch CPU={seen_dual_cpu.tolist()} GPU={seen_dual_gpu.tolist()}"
        )
    finally:
        fw.close()


def test_cargo_fast_world_snapshot_restore_and_selective_reset():
    _skip_if_no_cuda()
    fw = CargoFastWorld(12, device="cuda:0", nconmax=96, njmax=512)
    try:
        targ = torch.zeros((12, 18), device="cuda:0", dtype=torch.float32)
        for _ in range(3):
            fw.advance(targ)
        snap = fw.snapshot()
        q_saved = fw.qpos.clone()
        for _ in range(4):
            fw.advance(targ)

        mask = torch.zeros(12, device="cuda:0", dtype=torch.bool)
        mask[[0, 5, 11]] = True
        q_before_reset = fw.qpos.clone()
        fw.reset(mask)
        torch.testing.assert_close(fw.qpos[~mask], q_before_reset[~mask])
        assert float((fw.qpos[mask, :27] - torch.as_tensor(fw.spec.stand, device="cuda:0")).abs().max()) < 1e-6

        fw.restore(snap)
        torch.testing.assert_close(fw.qpos, q_saved)
    finally:
        fw.close()


def test_cargo_fast_world_cf_implicit_beak_kd_parity():
    """Verify CF_IMPLICIT_KD CargoFastWorld parity vs CPU implicit-damped CargoWorld."""
    _skip_if_no_cuda()
    import mujoco

    fw = CargoFastWorld(12, device="cuda:0", nconmax=96, njmax=512, cf_implicit_beak_kd=True)
    try:
        spec = fw.spec
        q0_list = []
        cpu_worlds = []
        for idx, (kind, mass, hot) in enumerate(fw.cases):
            cw = CargoWorld(kind=kind, pose=CargoPose(x=0.35 + 0.02 * (idx % 4), y=0.0, yaw=0.1 * idx), mass=mass, hot=hot)
            cw.model = copy.copy(cw.model)
            cw.data = mujoco.MjData(cw.model)
            b_dof = int(spec.qvel_adr[5])
            cw.model.dof_damping[b_dof] += float(cw.drive.kd[5])
            cw.reset()
            cw.drive.kd[5] = 0.0
            q0_list.append(cw.data.qpos.astype(np.float32))
            cpu_worlds.append(cw)

        q0_gpu = torch.as_tensor(np.stack(q0_list), device="cuda:0")
        fw.reset(torch.ones(12, device="cuda:0", dtype=torch.bool), qpos=q0_gpu)

        targets = np.repeat(spec.neutral.astype(np.float32)[None, :], 12, axis=0)
        targets[:, 5] = -0.10
        targets_gpu = torch.as_tensor(targets, device="cuda:0")

        max_beak_rom = 0.0
        for step_idx in range(9):
            if step_idx == 1:
                targets[:, 5] = -0.65
                targets_gpu = torch.as_tensor(targets, device="cuda:0")
            elif step_idx == 5:
                targets[:, 5] = 0.0
                targets_gpu = torch.as_tensor(targets, device="cuda:0")
            for cw in cpu_worlds:
                cw.step(targets[0].astype(np.float64))
            fw.advance(targets_gpu)
            torch.cuda.synchronize()
            assert int(fw.overflow.max().item()) == 0
            cpu_q = np.stack([cw.data.qpos for cw in cpu_worlds])
            gpu_q = fw.qpos.cpu().numpy()
            diff = np.abs(gpu_q[:, :27] - cpu_q[:, :27])
            dq = float(np.max(diff))
            worst_env, worst_idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
            tol = QPOS_TOL if step_idx == 0 else 5e-4
            assert dq < tol, (
                f"CF_IMPLICIT_KD parity step {step_idx} drifted: {dq} (env={worst_env}, qidx={worst_idx})"
            )
            max_beak_rom = max(max_beak_rom, float(fw.rom_excess.max().item()))
        assert max_beak_rom <= 0.001, f"CF_IMPLICIT_KD fast -0.65<->0.0 exceeded 0.001 rad ROM: {max_beak_rom}"
    finally:
        fw.close()
