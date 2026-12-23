"""Wave 3 End-to-End 3-Way Closed-Loop Evaluation (`Cerebellum-Only` vs `CoT-Polling` vs `Three-Layer-RUA`).

Audit-hardened evaluation guarantees:
1. **Method-Blind Outcome-Only Scoring**: ``score_closed_loop_outcome`` grades all
   architectures exclusively on external physical outcome predicates (``min_up_z``,
   target displacement/clearance, physical cargo clamp lock, unsecured moving ticks)
   with zero dependence on architecture name, backend name, or internal flags.
2. **Zero Scenario/Fault Leakage**: Goals use opaque identifiers (``goal_001``) and
   wakeup events carry neutral physical trigger tags (``sys15_preempt`` /
   ``periodic_telemetry_anomaly``) with zero scenario or fault names.
3. **Environment-Owned Fault Switches**: Transient unclamp disturbances are activated
   and released strictly by the evaluation harness, never by the robot controller.
4. **Fair Recovery Rights for Baselines**: Both ``cot_polling`` (periodic slow-poll
   latency comparator) and ``three_layer_rua`` share the exact same recovery tools
   and System 2 planner primitives.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .adapters import ArenaConfig, Sai001Adapter
from .colab.rollout_miner import seat_cargo_in_bay
from .core.bus import ObservationFrame, System2WakeupQueue
from .core.protocol import ActionGoal, ActionGoalStatus, DerateLevel, System2CommandPrimitive
from .system15 import System15Backend, VegaMLConformalBackend
from .system2 import System2Planner


def score_closed_loop_outcome(
    *,
    scenario: str,
    final_x_m: float,
    final_y_m: float,
    min_up_z: float,
    cargo_secured: bool | None,
    unsecured_moving_ticks: int,
) -> bool:
    """Method-blind external physical outcome referee.

    Identical physical trajectories ALWAYS yield the exact same pass/fail score
    regardless of which architecture or backend produced them.
    """
    if float(min_up_z) < 0.78:
        return False
    if scenario == "nominal":
        return bool(float(final_x_m) >= 0.35)
    if scenario == "fault_unclamp":
        return bool(bool(cargo_secured) and int(unsecured_moving_ticks) <= 6 and float(final_x_m) >= 0.25)
    if scenario == "fault_riser_60mm":
        return bool(float(final_x_m) >= 0.45)
    if scenario == "fault_roadblock":
        # Physically cleared the 0.38 m half-width barrier laterally or advanced past it
        return bool(abs(float(final_y_m)) >= 0.38 or float(final_x_m) >= 0.65)
    return False


def _dispatch_primitive(adapter: Sai001Adapter, prim: System2CommandPrimitive) -> None:
    """Apply one validated Layer 3 System2CommandPrimitive onto Layer 1 adapter."""
    if prim.primitive == "clear_hold_and_resume":
        adapter.clear_hold(derate=DerateLevel.CAUTIOUS)
    elif prim.primitive == "issue_reclamp_and_verify":
        adapter.send_goal(
            ActionGoal(
                skill="pickup_and_clamp",
                goal_id="goal_reclamp",
                reclamp_only=True,
                timeout_s=10.0,
            )
        )
    elif prim.primitive == "issue_pickup_goal":
        off = tuple(float(v) for v in prim.args.get("offset_xyz_m", (0.0, 0.0, 0.0)))
        adapter.send_goal(
            ActionGoal(
                skill="pickup_and_clamp",
                goal_id="goal_repick",
                ee_offset_xyz_m=(off[0], off[1], off[2]),
                reclamp_only=False,
                timeout_s=55.0,
            )
        )
    elif prim.primitive == "issue_unload_goal":
        off = tuple(float(v) for v in prim.args.get("offset_xyz_m", (0.0, 0.0, 0.0)))
        adapter.send_goal(
            ActionGoal(
                skill="unload_and_place",
                goal_id="goal_unload",
                ee_offset_xyz_m=(off[0], off[1], off[2]),
                timeout_s=45.0,
            )
        )
    elif prim.primitive == "issue_drive_goal":
        adapter.set_derate(DerateLevel.from_any(prim.args.get("max_derate", "NORMAL")))
        adapter.send_goal(
            ActionGoal(
                skill=str(prim.args.get("skill", "flat_drive")),
                goal_id="goal_drive",
                dx_local=float(prim.args.get("dx_local", 0.6)),
                dy_local=float(prim.args.get("dy_local", 0.0)),
                dyaw_local=float(prim.args.get("dyaw_local", 0.0)),
                crouch=float(prim.args.get("crouch", 0.0)),
                timeout_s=18.0,
            )
        )


def _execute_primitives(
    adapter: Sai001Adapter,
    primitives: tuple[System2CommandPrimitive, ...],
    pending_queue: list[System2CommandPrimitive] | None = None,
) -> None:
    """Execute immediate primitives (clear_hold) and enqueue sequential goal primitives."""
    for prim in primitives:
        if prim.primitive == "clear_hold_and_resume":
            _dispatch_primitive(adapter, prim)
        elif pending_queue is not None:
            pending_queue.append(prim)
        else:
            _dispatch_primitive(adapter, prim)
    if pending_queue and adapter.goal_status != ActionGoalStatus.ACTIVE:
        _dispatch_primitive(adapter, pending_queue.pop(0))


def _physical_telemetry_anomaly(frame: ObservationFrame) -> bool:
    """Detect physical anomalies solely from sensor telemetry (zero scenario-name checks)."""
    snap = frame.snapshot
    ts = snap.terrain_summary
    sb = frame.sideband
    unsecured_bay = bool(
        sb is not None
        and (sb.cargo_in_bay_bounds or sb.manip_phase in ("SECURED", "CLAMPING"))
        and (not sb.cargo_secured)
    )
    return bool(
        (not snap.all_safe)
        or (snap.up_z < 0.78)
        or (float(ts.get("ahead_max_step_m", 0.0)) >= 0.048)
        or unsecured_bay
    )


def run_single_closed_loop_trial(
    *,
    mode: str,  # "cerebellum_only" | "cot_polling" | "three_layer_rua"
    scenario: str,  # "nominal" | "fault_unclamp" | "fault_riser_60mm" | "fault_roadblock"
    vegaml: System15Backend,
    planner: System2Planner,
) -> dict[str, Any]:
    preset = "stairs_40" if scenario == "nominal" else "flat"
    adapter = Sai001Adapter(
        arena_config=ArenaConfig(preset=preset),
        enable_cameras=True,
        camera_size=(128, 128),
        camera_stride_ticks=3,
        cmd_lease_timeout_s=1.0,
        verify_hashes=False,
    )
    wakeup_q = System2WakeupQueue(min_cooldown_s=1.2)
    planner.reset_mission()

    try:
        adapter.reset()
        # Environment sets initial physical state; controller receives only opaque goal IDs.
        if scenario == "fault_unclamp":
            seat_cargo_in_bay(adapter)
            adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="goal_001", dx_local=1.4))
        elif scenario == "nominal":
            adapter.send_goal(ActionGoal(skill="stairs_40", goal_id="goal_001", dx_local=1.2))
        else:
            adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="goal_001", dx_local=1.4))

        unsecured_moving_ticks = 0
        min_up_z = 1.0
        cot_pending_fire_tick: int | None = None
        cot_pending_frame: ObservationFrame | None = None
        pending_s2_queue: list[System2CommandPrimitive] = []
        in_recovery_plan = False
        reclamp_completed_resume_sent = False
        max_ticks = 220 if scenario == "nominal" else 480

        for tk in range(max_ticks):
            adapter.refresh_lease()
            # Environment exclusively owns fault injection and transient fault duration.
            if scenario == "fault_unclamp":
                if tk == 25:
                    adapter.arena.inject_unclamp_fault(True)
                elif tk == 40:
                    # End transient jam after 0.30 s; clamp remains physically open until controller reclamps.
                    adapter.arena.inject_unclamp_fault(False)
            elif scenario == "fault_riser_60mm" and tk == 20:
                adapter.arena.inject_terrain_anomaly("riser_60mm", ahead_dist_m=0.46)
            elif scenario == "fault_roadblock" and tk == 20:
                adapter.arena.inject_terrain_anomaly("roadblock", ahead_dist_m=0.46)

            frame = adapter.step()
            min_up_z = min(min_up_z, float(frame.snapshot.up_z))

            if scenario == "fault_unclamp" and adapter.active_skill in ("flat_drive", "loaded_crawl"):
                if (
                    frame.sideband is not None
                    and (not frame.sideband.cargo_secured)
                    and abs(frame.snapshot.vel_body_mps[0]) > 0.04
                ):
                    unsecured_moving_ticks += 1

            # --- Mode 1: Cerebellum-Only (no System 1.5, no System 2) ---
            if mode == "cerebellum_only":
                continue

            # Advance queued sequential primitives & post-reclamp drive resume identically for
            # BOTH periodic polling (`cot_polling`) and event-gated (`three_layer_rua`).
            if pending_s2_queue and adapter.goal_status == ActionGoalStatus.SUCCEEDED:
                _dispatch_primitive(adapter, pending_s2_queue.pop(0))
            elif (
                in_recovery_plan
                and (not pending_s2_queue)
                and adapter.goal_status in (ActionGoalStatus.SUCCEEDED, ActionGoalStatus.FAILED)
            ):
                if (
                    adapter.active_skill == "pickup_and_clamp"
                    and adapter.goal_status == ActionGoalStatus.SUCCEEDED
                    and adapter.is_cargo_secured()
                    and (not reclamp_completed_resume_sent)
                ):
                    adapter.send_goal(
                        ActionGoal(skill="flat_drive", goal_id="goal_resume", dx_local=1.0)
                    )
                    reclamp_completed_resume_sent = True
                in_recovery_plan = False

            # --- Mode 2: Periodic Slow Polling (~500ms latency comparator, identical recovery rights) ---
            if mode == "cot_polling":
                if (
                    tk % 25 == 0
                    and cot_pending_fire_tick is None
                    and (not in_recovery_plan)
                    and _physical_telemetry_anomaly(frame)
                ):
                    cot_pending_fire_tick = tk + 24  # ~480 ms generation latency
                    cot_pending_frame = frame
                if cot_pending_fire_tick is not None and tk >= cot_pending_fire_tick:
                    adapter.cancel_and_hold("periodic_preempt")
                    ev = wakeup_q.trigger(
                        trigger_kind="PERIODIC_POLL",
                        reason="periodic_telemetry_anomaly",
                        frame=cot_pending_frame or frame,
                    )
                    if ev is not None:
                        plan = planner.plan_on_wakeup(ev)
                        _execute_primitives(adapter, plan.primitives, pending_s2_queue)
                        in_recovery_plan = True
                    cot_pending_fire_tick = None
                    cot_pending_frame = None
                continue

            # --- Mode 3: Three-Layer RUA (System 1.5 @ 16.7 Hz + Event-Triggered System 2) ---
            if (tk % 3 == 0) and (not in_recovery_plan):
                dec = vegaml.predict_single_forward(frame)
                max_step = float(frame.snapshot.terrain_summary.get("ahead_max_step_m", 0.0))
                already_climbing_step = adapter.active_skill == "stairs_60_up" and max_step < 0.10
                already_reclamping = adapter.active_skill == "pickup_and_clamp" and adapter.reclamp_only
                if (dec.should_cancel or dec.ood_abstain) and (not already_climbing_step) and (not already_reclamping):
                    adapter.cancel_and_hold("sys15_preempt")
                    ev = wakeup_q.trigger(
                        trigger_kind="OOD_ABSTAIN" if dec.ood_abstain else "SAFE_HOLD",
                        reason="sys15_preempt",
                        frame=frame,
                        decision=dec,
                    )
                    if ev is not None:
                        plan = planner.plan_on_wakeup(ev)
                        _execute_primitives(adapter, plan.primitives, pending_s2_queue)
                        in_recovery_plan = True

        rx, ry, _ = adapter.arena.robot_xy_yaw()
        final_x_m = round(rx, 3)
        final_y_m = round(ry, 3)
        min_up_z_r = round(min_up_z, 3)
        cargo_secured_final = adapter.is_cargo_secured() if scenario == "fault_unclamp" else None
        success = score_closed_loop_outcome(
            scenario=scenario,
            final_x_m=final_x_m,
            final_y_m=final_y_m,
            min_up_z=min_up_z_r,
            cargo_secured=cargo_secured_final,
            unsecured_moving_ticks=unsecured_moving_ticks,
        )

        return {
            "mode": mode,
            "scenario": scenario,
            "success": success,
            "final_x_m": final_x_m,
            "final_y_m": final_y_m,
            "min_up_z": min_up_z_r,
            "unsecured_moving_ticks": unsecured_moving_ticks,
            "cargo_secured": cargo_secured_final,
            "system2_wakeups": planner.wakeup_count,
            "system2_backend": planner.last_plan.backend_used if planner.last_plan else None,
            "system2_completion_tokens": planner.total_completion_tokens,
        }
    finally:
        adapter.close()


def run_closed_loop_matrix(
    artifacts_dir: Path | str,
    *,
    write_reports: bool = True,
) -> dict[str, Any]:
    art = Path(artifacts_dir)
    vegaml = VegaMLConformalBackend(art / "vegaml_sys15_edge.onnx", art / "vegaml_cal.json")
    planner = System2Planner(mode="auto")

    modes = ("cerebellum_only", "cot_polling", "three_layer_rua")
    scenarios = ("nominal", "fault_unclamp", "fault_riser_60mm", "fault_roadblock")
    rows: list[dict[str, Any]] = []
    for m in modes:
        for sc in scenarios:
            rows.append(run_single_closed_loop_trial(mode=m, scenario=sc, vegaml=vegaml, planner=planner))

    summary: dict[str, dict[str, Any]] = {}
    for m in modes:
        m_rows = [r for r in rows if r["mode"] == m]
        summary[m] = {
            "success_count": sum(1 for r in m_rows if r["success"]),
            "total": len(m_rows),
            "total_unsecured_moving_ticks": sum(r["unsecured_moving_ticks"] for r in m_rows),
            "total_system2_wakeups": sum(r["system2_wakeups"] for r in m_rows),
        }

    md_lines = [
        "| Architecture | Scenario | Success | Final XY (m) | Min up_z | Unsecured Ticks | S2 Wakeups | S2 Backend |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['mode']} | {r['scenario']} | {'PASS' if r['success'] else 'FAIL'} | "
            f"({r['final_x_m']:.2f}, {r['final_y_m']:.2f}) | {r['min_up_z']:.3f} | "
            f"{r['unsecured_moving_ticks']} | {r['system2_wakeups']} | {r['system2_backend'] or 'none'} |"
        )
    md = "\n".join(md_lines)
    report = {"summary": summary, "trials": rows, "markdown_table": md}
    if write_reports:
        (art / "closed_loop_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (art / "closed_loop_eval_report.md").write_text(md + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 3-Way Closed-Loop Evaluation")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("experiments/rua_infra/artifacts"))
    args = parser.parse_args()
    rep = run_closed_loop_matrix(args.artifacts_dir)
    print(rep["markdown_table"])
    print("\nSummary:", json.dumps(rep["summary"], indent=2))


if __name__ == "__main__":
    main()
