"""Self-contained CPU reproducibility & counterfactual audit for the 200 Hz `beak_input_rotor` pole.

Computes:
1. Full 18-joint ``mj_fullM`` diagonal inertia and 5 ms semi-implicit Euler discrete-time
   closed-loop eigenvalues under frozen explicit-``kd`` ``Drive.apply()`` vs. counterfactual
   implicit ``dof_damping`` (``CF_IMPLICIT_KD``) and elevated rotor armature
   (``CF_ARMATURE_0.002``).
2. Deterministic 50 Hz empty-beak stiction-boundary traces (``delta = -0.00270`` vs ``-0.00275``
   vs ``-0.00400``).
3. V2 ABI ``UnifiedTargets(skill="pickup")`` + PPO noise (``std=0.05`` and ``0.004``) counterfactuals.
4. Balanced pinch counterfactuals across all three cargo kinds (``standard``, ``blue``, ``red``).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np
import torch

from experiments.goose_v03_ppo.cargo import KINDS, CargoWorld, PickupGrader
from experiments.goose_v03_ppo.plant import PHYSICS_DT, SUBSTEPS
from experiments.goose_v03_ppo.v2.common.abi import (
    BEAK_AXIS,
    COMMAND_DIM,
    COMMAND_SLICE,
    PREVIOUS_TARGET_SLICE,
    TRANSPORT_MODE,
    V2_OBS_DIM,
    UnifiedTargets,
)

DEFAULT_AUDIT_PATH = Path(
    "/home/ethan/Projects/Sai_Lab/Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/pickup/beak_pole_audit.json"
)


def _coupled_linear_eigs(m_ii: float, kp: float, kd: float, damp: float, dt: float) -> tuple[list[complex], float]:
    """2x2 semi-implicit Euler transition eigenvalues for explicit (kp, kd) and implicit damping."""
    denom = m_ii + dt * damp
    a10 = -dt * kp / denom
    a11 = (m_ii - dt * kd) / denom
    a00 = 1.0 + dt * a10
    a01 = dt * a11
    mat = np.array([[a00, a01], [a10, a11]], dtype=np.float64)
    vals = np.linalg.eigvals(mat)
    max_abs = float(np.max(np.abs(vals)))
    return [complex(v) for v in vals], max_abs


def configure_world(
    *,
    kind: str = "standard",
    mass: str = "light",
    implicit_kd: bool = False,
    armature_override: float | None = None,
) -> CargoWorld:
    """Create a CargoWorld with an isolated MjModel copy and optional axis-5 counterfactual."""
    world = CargoWorld(kind=kind, mass=mass)
    world.model = copy.copy(world.model)
    world.data = mujoco.MjData(world.model)
    q_adr = int(world.spec.qpos_adr[BEAK_AXIS])
    jnt_id = world.model.jnt_qposadr.tolist().index(q_adr)
    jadr = int(world.model.jnt_dofadr[jnt_id])
    if abs(float(world.model.dof_armature[jadr]) - 0.0004) > 1e-9 or abs(float(world.model.dof_damping[jadr]) - 0.001) > 1e-9:
        raise RuntimeError(
            f"Shared cached MjModel was mutated before configure_world: arm={world.model.dof_armature[jadr]}, damp={world.model.dof_damping[jadr]}"
        )
    if implicit_kd:
        world.model.dof_damping[jadr] += float(world.drive.kd[BEAK_AXIS])
        world.drive.kd[BEAK_AXIS] = 0.0
    if armature_override is not None:
        world.model.dof_armature[jadr] = float(armature_override)
    world.reset()
    return world


def compute_18_joint_stability_table() -> list[dict]:
    """Compute diagonal mass-matrix inertia M_ii and 5 ms discrete poles across all 18 joints."""
    world = configure_world()
    model, data = world.model, world.data
    full_m = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, data, full_m)

    rows = []
    for axis, name in enumerate(world.spec.names):
        q_adr = int(world.spec.qpos_adr[axis])
        jnt_id = model.jnt_qposadr.tolist().index(q_adr)
        dof = int(model.jnt_dofadr[jnt_id])
        m_ii = float(full_m[dof, dof])
        kp = float(world.drive.kp[axis])
        kd = float(world.drive.kd[axis])
        damp = float(model.dof_damping[dof])
        arm = float(model.dof_armature[dof])
        fric = float(model.dof_frictionloss[dof])
        _, max_eig = _coupled_linear_eigs(m_ii, kp, kd, damp, PHYSICS_DT)
        _, max_eig_imp = _coupled_linear_eigs(m_ii, kp, 0.0, damp + kd, PHYSICS_DT)
        _, max_eig_arm = _coupled_linear_eigs(m_ii - arm + max(arm, 0.002), kp, kd, damp, PHYSICS_DT)
        rows.append(
            {
                "axis": axis,
                "joint": name,
                "armature": arm,
                "M_ii": m_ii,
                "kp": kp,
                "kd": kd,
                "dof_damping": damp,
                "frictionloss": fric,
                "range": [float(world.spec.hard_ranges[axis, 0]), float(world.spec.hard_ranges[axis, 1])],
                "kd_dt_over_M_ii": kd * PHYSICS_DT / m_ii,
                "max_abs_eig_5ms": max_eig,
                "gain_20ms_4substeps": float(max_eig**SUBSTEPS),
                "stable_200hz": bool(max_eig < 1.0),
                "cf_implicit_kd_max_abs_eig": max_eig_imp,
                "cf_armature_002_max_abs_eig": max_eig_arm,
            }
        )
    return rows


def _max_rom_fn(world: CargoWorld, lo_all: np.ndarray, hi_all: np.ndarray, q_adr: int) -> tuple[float, float]:
    qj = world.data.qpos[world.spec.qpos_adr]
    rom = float(np.maximum(0.0, np.maximum(lo_all - qj, qj - hi_all)).max())
    qb = float(world.data.qpos[q_adr])
    brom = float(max(0.0, lo_all[BEAK_AXIS] - qb, qb - hi_all[BEAK_AXIS]))
    return rom, brom


def run_empty_stiction_boundary() -> list[dict]:
    """Compare empty-beak deltas straddling the 0.03 Nm frictionloss rebound threshold."""
    results = []
    for label, imp, arm, delta, steps in [
        ("EXACT_200HZ_delta_-0.00270", False, None, -0.00270, 150),
        ("EXACT_200HZ_delta_-0.00275", False, None, -0.00275, 150),
        ("EXACT_200HZ_delta_-0.00400_clipped", False, None, -0.00400, 150),
        ("CF_IMPLICIT_KD_step_-0.65", True, None, -0.65, 150),
        ("CF_ARMATURE_0.002_step_-0.65", False, 0.002, -0.65, 150),
    ]:
        world = configure_world(implicit_kd=imp, armature_override=arm)
        q_adr = int(world.spec.qpos_adr[BEAK_AXIS])
        qd_adr = int(world.spec.qvel_adr[BEAK_AXIS])
        lo_all, hi_all = world.spec.hard_ranges.T
        cmd_lo, cmd_hi = world.spec.command_ranges.T
        tgt = world.spec.neutral.copy()
        max_rom = 0.0
        max_brom = 0.0
        max_qd = 0.0

        def obs(w: CargoWorld, _pre: np.ndarray, _rec: dict) -> None:
            nonlocal max_rom, max_brom, max_qd
            r, br = _max_rom_fn(w, lo_all, hi_all, q_adr)
            max_rom = max(max_rom, r)
            max_brom = max(max_brom, br)
            max_qd = max(max_qd, abs(float(w.data.qvel[qd_adr])))

        for k in range(steps):
            qb = float(world.data.qpos[q_adr])
            if abs(delta) > 0.1:
                tgt[BEAK_AXIS] = delta if k < 75 else 0.0
            else:
                tgt[BEAK_AXIS] = float(np.clip(qb + delta, cmd_lo[BEAK_AXIS], cmd_hi[BEAK_AXIS]))
            world.step(np.clip(tgt, cmd_lo, cmd_hi), observer=obs)

        results.append(
            {
                "case": label,
                "delta": delta,
                "implicit_kd": imp,
                "armature": float(world.model.dof_armature[world.model.jnt_dofadr[world.model.jnt_qposadr.tolist().index(q_adr)]]),
                "end_qb": float(world.data.qpos[q_adr]),
                "max_abs_qd": max_qd,
                "max_rom_excess": max_rom,
                "max_beak_rom_excess": max_brom,
            }
        )
    return results


def run_unified_targets_ppo_probe() -> list[dict]:
    """Apply UnifiedTargets(skill='pickup') + PPO Gaussian beak noise while keeping legs neutral."""
    w0 = CargoWorld()
    ut = UnifiedTargets(w0.spec, skill="pickup")
    results = []
    cases = [
        ("EXACT_200HZ", False, None, 0.050),
        ("EXACT_200HZ", False, None, 0.004),
        ("CF_IMPLICIT_KD", True, None, 0.050),
        ("CF_ARMATURE_0.002", False, 0.002, 0.050),
    ]
    for cfg_name, imp, arm, std_level in cases:
        world = configure_world(implicit_kd=imp, armature_override=arm)
        q_adr = int(world.spec.qpos_adr[BEAK_AXIS])
        qd_adr = int(world.spec.qvel_adr[BEAK_AXIS])
        lo_all, hi_all = world.spec.hard_ranges.T
        cmd_lo, cmd_hi = world.spec.command_ranges.T
        rng = np.random.default_rng(123)
        prev_t = np.zeros(18, dtype=np.float32)
        max_rom = 0.0
        max_brom = 0.0
        max_qd = 0.0

        def obs_fn(w: CargoWorld, _pre: np.ndarray, _rec: dict) -> None:
            nonlocal max_rom, max_brom, max_qd
            r, br = _max_rom_fn(w, lo_all, hi_all, q_adr)
            max_rom = max(max_rom, r)
            max_brom = max(max_brom, br)
            max_qd = max(max_qd, abs(float(w.data.qvel[qd_adr])))

        for k in range(150):
            obs = torch.zeros(1, V2_OBS_DIM)
            obs[0, PREVIOUS_TARGET_SLICE] = torch.from_numpy(prev_t)
            obs[0, COMMAND_SLICE][..., TRANSPORT_MODE] = 1.0
            act = torch.zeros(1, 18)
            mean = -0.7 if k < 75 else 0.0
            act[0, BEAK_AXIS] = float(np.clip(mean + rng.normal(0.0, std_level), -1.0, 1.0))
            with torch.no_grad():
                tgt = ut(act, obs)[0].numpy().astype(np.float64)
            tgt_stand = world.spec.neutral.copy()
            tgt_stand[BEAK_AXIS] = tgt[BEAK_AXIS]
            prev_t[BEAK_AXIS] = float(tgt[BEAK_AXIS])
            world.step(np.clip(tgt_stand, cmd_lo, cmd_hi), observer=obs_fn)

        results.append(
            {
                "config": cfg_name,
                "ppo_beak_std": std_level,
                "max_rom_excess": max_rom,
                "max_beak_rom_excess": max_brom,
                "max_abs_qd": max_qd,
                "end_qb": float(world.data.qpos[q_adr]),
                "passes_rom_gate_0001": bool(max_rom <= 0.001),
            }
        )
    return results


def _run_pinch_case(kind: str, dq: float, *, implicit_kd: bool = False, armature_override: float | None = None) -> dict:
    world = configure_world(kind=kind, mass="light", implicit_kd=implicit_kd, armature_override=armature_override)
    q_adr = int(world.spec.qpos_adr[BEAK_AXIS])
    qd_adr = int(world.spec.qvel_adr[BEAK_AXIS])
    lo_all, hi_all = world.spec.hard_ranges.T
    cmd_lo, cmd_hi = world.spec.command_ranges.T
    tgt = world.spec.neutral.copy()

    open_qb = -0.52 if kind == "standard" else -0.28
    open_ticks = 280 if kind == "standard" else 180
    anti_ticks = 80 if kind == "standard" else 35
    total_ticks = 180 if kind == "standard" else 120

    for _ in range(open_ticks):
        qb = float(world.data.qpos[q_adr])
        tgt[BEAK_AXIS] = float(np.clip(qb + np.clip(open_qb - qb, -0.0020, 0.0020), cmd_lo[BEAK_AXIS], 0.0))
        world.step(tgt)

    lo_f = world.cargo.pads[world.model.geom("lower_grip_cassette_pad__grip_plane").id]
    up_f = world.cargo.pads[world.model.geom("upper_grip_cassette_pad__grip_plane").id]
    lo_poly = lo_f.polygon_world(world.data)
    up_poly = up_f.polygon_world(world.data)
    tab_gid = min(world.cargo.geoms, key=lambda g: float(world.model.geom_pos[g, 0]))
    tab_x = float(world.model.geom_pos[tab_gid, 0])
    tab_z = float(world.model.geom_pos[tab_gid, 2])
    if kind == "standard":
        tip_mid = 0.5 * (lo_poly[np.argmax(lo_poly[:, 0])] + up_poly[np.argmax(up_poly[:, 0])])
        cargo_pos = [tip_mid[0] + 0.008 + 0.018, tip_mid[1], tip_mid[2] - tab_z]
    else:
        mid = 0.5 * (lo_poly.mean(axis=0) + up_poly.mean(axis=0))
        cargo_pos = [mid[0] - tab_x, mid[1], mid[2] - tab_z]
    world.data.qpos[world.cargo.qadr : world.cargo.qadr + 3] = cargo_pos
    world.data.qpos[world.cargo.qadr + 3 : world.cargo.qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    world.data.qvel[world.cargo.dadr : world.cargo.dadr + 6] = 0.0
    world.forward()

    grader = PickupGrader(world)
    max_rom = 0.0
    max_brom = 0.0
    max_qd = 0.0
    min_qb = float(world.data.qpos[q_adr])
    max_qb = min_qb
    max_f = [0.0, 0.0]
    dual_ticks = 0

    def obs_fn(w: CargoWorld, pre: np.ndarray, rec: dict) -> None:
        nonlocal max_rom, max_brom, max_qd, min_qb, max_qb
        grader(w, pre, rec)
        r, br = _max_rom_fn(w, lo_all, hi_all, q_adr)
        max_rom = max(max_rom, r)
        max_brom = max(max_brom, br)
        qb_now = float(w.data.qpos[q_adr])
        min_qb = min(min_qb, qb_now)
        max_qb = max(max_qb, qb_now)
        max_qd = max(max_qd, abs(float(w.data.qvel[qd_adr])))

    for k in range(total_ticks):
        world.data.xfrc_applied[:] = 0.0
        if k < anti_ticks:
            world.data.xfrc_applied[world.cargo.body, 2] = world.cargo.weight
        qb = float(world.data.qpos[q_adr])
        tgt[BEAK_AXIS] = float(np.clip(qb + dq, cmd_lo[BEAK_AXIS], 0.0))
        world.step(np.clip(tgt, cmd_lo, cmd_hi), observer=obs_fn)
        if grader.sample is not None:
            f = grader.sample["pad_force_n"]
            max_f[0] = max(max_f[0], float(f[0]))
            max_f[1] = max(max_f[1], float(f[1]))
            dual_ticks += int(grader.sample["dual"])
    world.data.xfrc_applied[:] = 0.0

    cfg_name = "CF_IMPLICIT_KD" if implicit_kd else ("CF_ARMATURE_0.002" if armature_override else "EXACT_200HZ")
    return {
        "config": cfg_name,
        "kind": kind,
        "dq_close": dq,
        "total_ticks": total_ticks,
        "max_pad_force_n": max_f,
        "dual_ticks": dual_ticks,
        "max_rom_excess": max_rom,
        "max_beak_rom_excess": max_brom,
        "min_qb": min_qb,
        "max_qb": max_qb,
        "max_abs_qd": max_qd,
        "end_cargo_z_m": float(world.data.qpos[world.cargo.qadr + 2]),
        "passes_rom_gate_0001": bool(max_rom <= 0.001),
    }


def run_pinch_counterfactuals() -> list[dict]:
    """Compare cargo tab pinch stability across EXACT_200HZ vs CF_IMPLICIT_KD vs CF_ARMATURE_0.002."""
    rows = []
    for imp, arm, dqs in [
        (False, None, [0.0018, 0.0025]),
        (True, None, [0.0025, 0.0200]),
        (False, 0.002, [0.0025, 0.0200]),
    ]:
        for kind in KINDS:
            for dq in dqs:
                rows.append(_run_pinch_case(kind, dq, implicit_kd=imp, armature_override=arm))
    return rows


def measure_closed_pad_gap_mm() -> float:
    """Verify upper-to-lower pad center distance at beak_input_rotor = 0.0."""
    world = configure_world()
    up_f = world.cargo.pads[world.model.geom("upper_grip_cassette_pad__grip_plane").id]
    lo_f = world.cargo.pads[world.model.geom("lower_grip_cassette_pad__grip_plane").id]
    dz = float(up_f.polygon_world(world.data)[:, 2].mean() - lo_f.polygon_world(world.data)[:, 2].mean())
    return dz * 1000.0


def build_audit() -> dict:
    """Run all reproducibility checks and return JSON-serializable audit dictionary."""
    table = compute_18_joint_stability_table()
    beak_row = table[BEAK_AXIS]
    return {
        "physics_dt_s": PHYSICS_DT,
        "substeps": SUBSTEPS,
        "rom_gate_rad": 0.001,
        "beak_closed_pad_gap_mm": measure_closed_pad_gap_mm(),
        "beak_axis_summary": beak_row,
        "joint_stability_table": table,
        "empty_stiction_boundary": run_empty_stiction_boundary(),
        "unified_targets_ppo_probe": run_unified_targets_ppo_probe(),
        "cargo_pinch_counterfactuals": run_pinch_counterfactuals(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce 200 Hz beak_input_rotor stability audit.")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_AUDIT_PATH)
    args = parser.parse_args(argv)

    audit = build_audit()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(audit, indent=2) + "\n")

    print("=== 18-joint 200 Hz discrete stability summary ===")
    for row in audit["joint_stability_table"]:
        flag = "UNSTABLE" if not row["stable_200hz"] else "ok"
        print(
            f"  [{row['axis']:2d}] {row['joint']:18s} M={row['M_ii']:.6f} kp={row['kp']:5.1f} kd={row['kd']:5.2f} "
            f"kd*dt/M={row['kd_dt_over_M_ii']:.4f} max|eig|={row['max_abs_eig_5ms']:.4f} "
            f"(cf_imp={row['cf_implicit_kd_max_abs_eig']:.4f}, cf_arm={row['cf_armature_002_max_abs_eig']:.4f}) [{flag}]"
        )
    print(f"\nClosed pad gap at beak=0.0: {audit['beak_closed_pad_gap_mm']:.2f} mm")
    print("\n=== UnifiedTargets + PPO beak noise ===")
    for row in audit["unified_targets_ppo_probe"]:
        print(
            f"  {row['config']:18s} std={row['ppo_beak_std']:.3f} -> max_rom={row['max_rom_excess']:.5f} "
            f"max|qd|={row['max_abs_qd']:6.2f} pass={row['passes_rom_gate_0001']}"
        )
    print("\n=== Cargo pinch counterfactuals ===")
    for row in audit["cargo_pinch_counterfactuals"]:
        f0, f1 = row["max_pad_force_n"]
        print(
            f"  {row['config']:18s} {row['kind']:8s} dq=+{row['dq_close']:.4f} -> "
            f"dual={row['dual_ticks']:3d}/{row['total_ticks']} maxF=({f0:5.1f},{f1:5.1f})N "
            f"rom={row['max_rom_excess']:.5f} z={row['end_cargo_z_m']:.3f}m pass={row['passes_rom_gate_0001']}"
        )
    print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
