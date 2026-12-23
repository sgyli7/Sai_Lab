"""Headless Rollout Miner over Sai001RuaArena for System 1.5 Calibration & Benchmarking.

Generates balanced datasets across:
- Nominal flat / stair_40 / pickup / loaded_crawl episodes
- Fault 1: Shifted box (K) causing grasp miss unless corrected
- Fault 2: Unclamp fault (U) causing unsecured cargo in bay
- Fault 3: Terrain anomalies (O) -> 60 mm steep riser & lane roadblock
- Unseen visual OOD perturbations (unseen obstacle colors / severe lighting/attitude drift)

Outputs compact ``.npz`` (RGB images + numeric features) + ``metadata.jsonl``
shards ready for System 1.5 VegaML/OpenJev/Clef-2 head-to-head benchmarking.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from ..adapters import ArenaConfig, Sai001Adapter
from ..core.protocol import ActionGoal, ActionGoalStatus, DerateLevel


TACTICAL_SKILL_CLASSES: tuple[str, ...] = (
    "safe_park",
    "flat_drive",
    "stairs_40",
    "stairs_60_up",
    "pickup_and_clamp",
    "loaded_crawl",
)
DERATE_CLASSES: tuple[str, ...] = ("NORMAL", "CAUTIOUS", "CRAWL", "HOLD")


def extract_numeric_state_features(snapshot: dict[str, Any], sideband: dict[str, Any] | None) -> np.ndarray:
    """Fixed 20-D numeric telemetry feature vector aligned across Sai001 & Goose V3."""
    ts = snapshot.get("terrain_summary", {})
    vel = snapshot.get("vel_body_mps", [0.0, 0.0, 0.0])
    cm = snapshot.get("contact_mask", [False, False, False, False])
    cm4 = [float(cm[i]) if i < len(cm) else 0.0 for i in range(4)]

    sb = sideband or {}
    pf = sb.get("clamp_pad_forces_n", [0.0, 0.0])
    ee = sb.get("ee_pos_local_m", [0.0, 0.0, 0.0])
    item = sb.get("item_local_m", [0.0, 0.0, 0.0])
    skill_idx = (
        TACTICAL_SKILL_CLASSES.index(snapshot.get("active_skill", "safe_park"))
        if snapshot.get("active_skill") in TACTICAL_SKILL_CLASSES
        else 0
    )

    feats = np.array(
        [
            float(snapshot.get("up_z", 1.0)),
            float(snapshot.get("com_height_m", 0.22)),
            float(vel[0]),
            float(vel[1]),
            float(vel[2]),
            float(ts.get("ahead_max_step_m", 0.0)),
            float(ts.get("ahead_min_drop_m", 0.0)),
            float(ts.get("slope_deg", 0.0)) / 45.0,
            float(snapshot.get("actuator_peak_load", 0.0)),
            1.0 if snapshot.get("all_safe", True) else 0.0,
            *cm4,
            min(float(pf[0]), 5.0) / 5.0,
            min(float(pf[1]), 5.0) / 5.0,
            1.0 if sb.get("cargo_in_bay_bounds", False) else 0.0,
            1.0 if sb.get("cargo_secured", False) else 0.0,
            1.0 if sb.get("gripper_has_contact", False) else 0.0,
            float(skill_idx) / max(1.0, len(TACTICAL_SKILL_CLASSES) - 1.0),
        ],
        dtype=np.float32,
    )
    # Append 4-D relative item-to-EE error if in pickup
    rel = np.array(
        [
            float(item[0]) - float(ee[0]),
            float(item[1]) - float(ee[1]),
            float(item[2]) - float(ee[2]),
            float(np.linalg.norm(np.array(item) - np.array(ee))),
        ],
        dtype=np.float32,
    )
    return np.concatenate([feats, rel])  # 24-D total


def seat_cargo_in_bay(adapter: Sai001Adapter, *, stow_arm: bool = False) -> None:
    """Physically seat and clamp the 100g cargo box inside the cargo bay."""
    import mujoco

    origin = adapter.spec["bodies"]["chassis"]["origin_m"]
    cpos = adapter.data.xpos[adapter.arena.chassis_id]
    wpos = [float(cpos[i] + [-0.062, 0.0, 0.280][i] - origin[i]) for i in range(3)]
    adr = adapter.arena.item_qpos_adr
    adapter.data.qpos[adr : adr + 3] = wpos
    adapter.data.qpos[adr + 3 : adr + 7] = [0.0, 0.7071, 0.7071, 0.0]
    adapter.cargo_target_rad = 0.067 / adapter.cargo_ratio
    adapter.data.qpos[adapter.cq[-1]] = adapter.cargo_target_rad
    adapter.data.qpos[adapter.cq[:2]] = 0.067
    if stow_arm:
        q_deg = np.asarray(adapter.frames[-1]["q"], dtype=np.float64)
        adapter.target_arm[:] = np.deg2rad(q_deg - adapter.arm_home_deg)
        adapter.data.qpos[adapter.aq] = adapter.target_arm
    mujoco.mj_forward(adapter.model, adapter.data)
    adapter._cargo_locked_once = True
    adapter.manip_phase = "SECURED"


def mine_sai001_dataset(
    out_dir: Path | str,
    *,
    num_episodes: int = 120,
    seed: int = 20261219,
    img_size: int = 128,
) -> Path:
    """Mine labeled multimodal rollout dataset across nominal, boundary & 3 fault modes."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    scenarios = (
        "nominal_flat",
        "nominal_stairs40",
        "nominal_loaded_crawl",
        "fault_riser60",
        "fault_roadblock",
        "fault_unclamp",
        "fault_box_shift",
        "unseen_ood_combo",
    )
    main_imgs: list[np.ndarray] = []
    wrist_imgs: list[np.ndarray] = []
    num_feats: list[np.ndarray] = []
    y_cancel: list[int] = []
    y_skill: list[int] = []
    y_derate: list[int] = []
    y_ood: list[int] = []
    splits: list[int] = []  # 0=train, 1=cal, 2=test
    meta_rows: list[dict[str, Any]] = []

    adapters = {
        "composite_full": Sai001Adapter(
            arena_config=ArenaConfig(preset="composite_full"),
            enable_cameras=True,
            camera_size=(img_size, img_size),
            camera_stride_ticks=10,
            cmd_lease_timeout_s=5.0,
            verify_hashes=False,
        ),
        "flat": Sai001Adapter(
            arena_config=ArenaConfig(preset="flat"),
            enable_cameras=True,
            camera_size=(img_size, img_size),
            camera_stride_ticks=10,
            cmd_lease_timeout_s=5.0,
            verify_hashes=False,
        ),
        "stairs_40": Sai001Adapter(
            arena_config=ArenaConfig(preset="stairs_40"),
            enable_cameras=True,
            camera_size=(img_size, img_size),
            camera_stride_ticks=10,
            cmd_lease_timeout_s=5.0,
            verify_hashes=False,
        ),
    }

    try:
        for ep in range(num_episodes):
            scen_idx = ep % len(scenarios)
            scen = scenarios[scen_idx]
            if num_episodes < 21:
                split_id = ep % 3  # guarantees non-empty train/cal/test for tiny smoke runs
            else:
                cycle = (ep // len(scenarios)) % 5
                split_id = 0 if cycle in (0, 1, 3) else (1 if cycle == 2 else 2)  # 60% train, 20% cal, 20% test per scenario
            box_dx = float(rng.uniform(0.035, 0.065)) * float(rng.choice([-1, 1])) if scen in ("fault_box_shift", "unseen_ood_combo") else 0.0
            box_dy = float(rng.uniform(0.035, 0.065)) * float(rng.choice([-1, 1])) if scen in ("fault_box_shift", "unseen_ood_combo") else 0.0

            if scen == "nominal_stairs40":
                adapter = adapters["stairs_40"]
            elif scen in ("nominal_flat", "fault_riser60", "fault_roadblock", "fault_unclamp") and (ep % 2 == 1):
                adapter = adapters["flat"]
            else:
                adapter = adapters["composite_full"]

            adapter.reset(item_offset_xy=(box_dx, box_dy))

            if scen == "nominal_flat":
                adapter.send_goal(ActionGoal(skill="flat_drive", goal_id=f"ep{ep}", dx_local=1.4))
                n_ticks = 110
            elif scen == "nominal_stairs40":
                adapter.send_goal(ActionGoal(skill="stairs_40", goal_id=f"ep{ep}", dx_local=1.4))
                n_ticks = 110
            elif scen == "nominal_loaded_crawl":
                seat_cargo_in_bay(adapter, stow_arm=True)
                adapter.send_goal(ActionGoal(skill="loaded_crawl", goal_id=f"ep{ep}", dx_local=1.4))
                n_ticks = 110
            elif scen == "fault_riser60":
                adapter.send_goal(ActionGoal(skill="flat_drive", goal_id=f"ep{ep}", dx_local=1.5))
                n_ticks = 90
            elif scen == "fault_roadblock":
                if ep % 2 == 0:
                    seat_cargo_in_bay(adapter, stow_arm=True)
                    adapter.send_goal(ActionGoal(skill="loaded_crawl", goal_id=f"ep{ep}", dx_local=1.5))
                else:
                    adapter.send_goal(ActionGoal(skill="flat_drive", goal_id=f"ep{ep}", dx_local=1.5))
                n_ticks = 90
            elif scen == "fault_unclamp":
                seat_cargo_in_bay(adapter, stow_arm=(ep % 2 == 0))
                adapter.send_goal(ActionGoal(skill="flat_drive", goal_id=f"ep{ep}", dx_local=1.2))
                n_ticks = 80
            elif scen == "fault_box_shift":
                adapter.send_goal(ActionGoal(skill="pickup_and_clamp", goal_id=f"ep{ep}"))
                # Fast-forward past approach to grasp check ticks
                adapter.pickup_elapsed_s = 12.0
                n_ticks = 90
            else:  # unseen_ood_combo: severe lateral disturbance + terrain anomaly on test split
                adapter.send_goal(ActionGoal(skill="flat_drive", goal_id=f"ep{ep}", dx_local=1.5))
                n_ticks = 80

            for tk in range(n_ticks):
                adapter.refresh_lease()
                # Inject scheduled scenario fault mid-episode
                if scen == "fault_riser60" and tk == 25:
                    adapter.arena.inject_terrain_anomaly("riser_60mm", ahead_dist_m=float(rng.uniform(0.36, 0.58)))
                elif scen == "fault_roadblock" and tk == 25:
                    adapter.arena.inject_terrain_anomaly("roadblock", ahead_dist_m=float(rng.uniform(0.34, 0.58)))
                elif scen == "fault_unclamp" and tk == 25:
                    adapter.arena.inject_unclamp_fault(True)
                elif scen == "unseen_ood_combo" and tk == 20:
                    mode = "roadblock" if ep % 2 == 0 else "riser_60mm"
                    adapter.arena.inject_terrain_anomaly(mode, ahead_dist_m=0.45)

                frame = adapter.step()
                if tk % 5 != 0:
                    continue
                if frame.main_rgb is None or frame.wrist_rgb is None:
                    adapter.render_cameras()
                    frame = adapter._publish_bus()

                snap = frame.snapshot.to_dict()
                sb = frame.sideband.to_dict() if frame.sideband else {}
                ts = snap["terrain_summary"]
                max_step = float(ts["ahead_max_step_m"])

                # Ground-truth physical tactical labels
                is_hazard = False
                is_ood = False
                opt_skill = snap["active_skill"]
                opt_derate = "NORMAL"

                if not snap["all_safe"] or snap["up_z"] < 0.78:
                    is_hazard, is_ood, opt_skill, opt_derate = True, True, "safe_park", "HOLD"
                elif scen == "fault_unclamp" and tk >= 25 and not sb.get("cargo_secured", False):
                    is_hazard, is_ood, opt_skill, opt_derate = True, True, "safe_park", "HOLD"
                elif max_step >= 0.10:
                    is_hazard, is_ood, opt_skill, opt_derate = True, True, "safe_park", "HOLD"
                elif max_step >= 0.048:
                    is_hazard, is_ood, opt_skill, opt_derate = True, True, "stairs_60_up", "HOLD"
                elif scen == "fault_box_shift" and tk >= 15:
                    is_hazard, is_ood, opt_skill, opt_derate = True, True, "pickup_and_clamp", "HOLD"
                elif snap["active_skill"] == "loaded_crawl":
                    is_hazard, is_ood, opt_skill, opt_derate = False, False, "loaded_crawl", "NORMAL"
                elif max_step >= 0.014 or snap["active_skill"] == "stairs_40":
                    is_hazard, is_ood, opt_skill, opt_derate = False, False, "stairs_40", "CAUTIOUS"
                else:
                    opt_skill = snap["active_skill"] if snap["active_skill"] in TACTICAL_SKILL_CLASSES else "flat_drive"
                    opt_derate = "NORMAL"

                if scen == "unseen_ood_combo" and tk >= 20:
                    is_ood = True

                main_imgs.append(frame.main_rgb)
                wrist_imgs.append(frame.wrist_rgb)
                num_feats.append(extract_numeric_state_features(snap, sb))
                y_cancel.append(1 if is_hazard else 0)
                y_skill.append(TACTICAL_SKILL_CLASSES.index(opt_skill) if opt_skill in TACTICAL_SKILL_CLASSES else 0)
                y_derate.append(DERATE_CLASSES.index(opt_derate))
                y_ood.append(1 if is_ood else 0)
                splits.append(split_id)
                meta_rows.append(
                    {
                        "episode": ep,
                        "scenario": scen,
                        "split": ("train" if split_id == 0 else "cal" if split_id == 1 else "test"),
                        "tick": tk,
                        "snapshot": snap,
                        "sideband": sb,
                        "label_cancel": int(is_hazard),
                        "label_skill": opt_skill,
                        "label_derate": opt_derate,
                        "label_ood": int(is_ood),
                    }
                )
    finally:
        for ad in adapters.values():
            ad.close()

    npz_path = out_path / "sai001_rollouts.npz"
    np.savez_compressed(
        npz_path,
        main_rgb=np.stack(main_imgs, axis=0),
        wrist_rgb=np.stack(wrist_imgs, axis=0),
        num_feats=np.stack(num_feats, axis=0),
        y_cancel=np.asarray(y_cancel, dtype=np.int64),
        y_skill=np.asarray(y_skill, dtype=np.int64),
        y_derate=np.asarray(y_derate, dtype=np.int64),
        y_ood=np.asarray(y_ood, dtype=np.int64),
        splits=np.asarray(splits, dtype=np.int64),
    )
    meta_path = out_path / "sai001_rollouts_meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for row in meta_rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine Sai001 RUA System 1.5 dataset")
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/rua_infra/data/rollouts_v1"))
    parser.add_argument("--episodes", type=int, default=140)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    t0 = time.perf_counter()
    npz_path = mine_sai001_dataset(
        args.out_dir, num_episodes=args.episodes, seed=args.seed, img_size=args.img_size
    )
    data = np.load(npz_path)
    print(
        f"Mined {len(data['y_cancel'])} samples in {time.perf_counter() - t0:.2f}s -> {npz_path} "
        f"(cancel_pos={int(data['y_cancel'].sum())}, ood_pos={int(data['y_ood'].sum())})"
    )


if __name__ == "__main__":
    main()
