"""Multi-View Side-by-Side Comparison MP4 Renderer (`Cerebellum-Only` vs `Three-Layer-RUA`)."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..adapters import ArenaConfig, Sai001Adapter
from ..core.bus import System2WakeupQueue
from ..core.protocol import ActionGoal, ActionGoalStatus, System2CommandPrimitive
from ..eval_closed_loop import _dispatch_primitive, _execute_primitives
from ..system15 import VegaMLConformalBackend
from ..system2 import System2Planner


def _render_panel(
    adapter: Sai001Adapter,
    ext_renderer: mujoco.Renderer,
    *,
    title: str,
    lamp_text: str,
    lamp_color: tuple[int, int, int],
    hud_lines: list[str],
    main_rgb: np.ndarray | None,
    wrist_rgb: np.ndarray | None,
) -> np.ndarray:
    ext_cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(ext_cam)
    ext_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ext_cam.lookat[:] = adapter.data.xpos[adapter.arena.chassis_id]
    ext_cam.distance = 1.45
    ext_cam.azimuth = 132.0
    ext_cam.elevation = -22.0
    ext_renderer.update_scene(adapter.data, camera=ext_cam)
    base = ext_renderer.render().copy()

    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    pw, ph = img.size

    # Top title banner
    draw.rectangle([0, 0, pw, 54], fill=(16, 22, 30))
    draw.text((12, 8), title, fill=(235, 242, 250))
    draw.rectangle([pw - 220, 8, pw - 10, 44], fill=lamp_color)
    draw.text((pw - 210, 18), lamp_text, fill=(255, 255, 255))

    # Bottom HUD bar
    draw.rectangle([0, ph - 62, pw, ph], fill=(16, 22, 30))
    for i, line in enumerate(hud_lines[:2]):
        draw.text((12, ph - 54 + i * 24), line, fill=(210, 225, 240))

    # Top-right PiP cameras
    if main_rgb is not None:
        pip_m = Image.fromarray(main_rgb).resize((112, 112), Image.Resampling.BILINEAR)
        img.paste(pip_m, (pw - 122, 62))
        draw.rectangle([pw - 122, 62, pw - 10, 174], outline=(70, 180, 255), width=2)
        draw.text((pw - 118, 64), "main_cam", fill=(255, 255, 0))
    if wrist_rgb is not None:
        pip_w = Image.fromarray(wrist_rgb).resize((112, 112), Image.Resampling.BILINEAR)
        img.paste(pip_w, (pw - 122, 182))
        draw.rectangle([pw - 122, 182, pw - 10, 294], outline=(255, 180, 70), width=2)
        draw.text((pw - 118, 184), "wrist_cam", fill=(255, 255, 0))

    return np.asarray(img, dtype=np.uint8)


def render_comparison_video(
    *,
    artifacts_dir: Path | str = Path("experiments/rua_infra/artifacts"),
    out_mp4: Path | str = Path("experiments/rua_infra/artifacts/rua_comparison_demo.mp4"),
    ticks: int = 180,
) -> Path:
    art = Path(artifacts_dir)
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vegaml = VegaMLConformalBackend(art / "vegaml_sys15_edge.onnx", art / "vegaml_cal.json")
    planner = System2Planner(mode="auto")
    wakeup_q = System2WakeupQueue(min_cooldown_s=1.2)

    left = Sai001Adapter(arena_config=ArenaConfig(preset="flat"), enable_cameras=True, camera_size=(128, 128), camera_stride_ticks=2, cmd_lease_timeout_s=2.0, verify_hashes=False)
    right = Sai001Adapter(arena_config=ArenaConfig(preset="flat"), enable_cameras=True, camera_size=(128, 128), camera_stride_ticks=2, cmd_lease_timeout_s=2.0, verify_hashes=False)
    r_left = mujoco.Renderer(left.model, height=480, width=640)
    r_right = mujoco.Renderer(right.model, height=480, width=640)

    try:
        lf = left.reset()
        rf = right.reset()
        left.send_goal(ActionGoal(skill="flat_drive", goal_id="left_blind", dx_local=1.4))
        right.send_goal(ActionGoal(skill="flat_drive", goal_id="right_rua", dx_local=1.4))
        last_dec = vegaml.predict_single_forward(rf)
        handled = False
        pending_s2_queue: list[System2CommandPrimitive] = []

        frames_out: list[np.ndarray] = []
        for tk in range(ticks):
            left.refresh_lease()
            right.refresh_lease()
            if tk == 25:
                left.arena.inject_terrain_anomaly("roadblock", ahead_dist_m=0.46)
                right.arena.inject_terrain_anomaly("roadblock", ahead_dist_m=0.46)

            lf = left.step()
            rf = right.step()
            if pending_s2_queue and right.goal_status == ActionGoalStatus.SUCCEEDED:
                _dispatch_primitive(right, pending_s2_queue.pop(0))

            if tk % 3 == 0:
                last_dec = vegaml.predict_single_forward(rf)
                if not handled and (last_dec.should_cancel or last_dec.ood_abstain):
                    right.cancel_and_hold(f"sys15:{last_dec.reason}")
                    ev = wakeup_q.trigger(trigger_kind="OOD_ABSTAIN", reason=last_dec.reason, frame=rf, decision=last_dec)
                    if ev is not None:
                        plan = planner.plan_on_wakeup(ev)
                        _execute_primitives(right, plan.primitives, pending_s2_queue)
                        handled = True

            if tk % 2 == 0:
                lp = _render_panel(
                    left,
                    r_left,
                    title="Baseline: Cerebellum-Only (Blind)",
                    lamp_text="NO SYSTEM 1.5 GATE",
                    lamp_color=(130, 50, 50),
                    hud_lines=[
                        f"skill={lf.snapshot.active_skill} x={left.arena.robot_xy_yaw()[0]:.2f}m up_z={lf.snapshot.up_z:.3f}",
                        f"roadblock impact risk: step={lf.snapshot.terrain_summary['ahead_max_step_m']:.2f}m",
                    ],
                    main_rgb=lf.main_rgb,
                    wrist_rgb=lf.wrist_rgb,
                )
                lamp_t = "RED: SAFE_HOLD + OOD" if (rf.snapshot.goal_status == "SAFE_HOLD" or last_dec.ood_abstain) else ("AMBER: DETOUR" if handled else "GREEN: NOMINAL")
                lamp_c = (195, 45, 45) if "RED" in lamp_t else ((200, 140, 30) if handled else (40, 145, 75))
                rp = _render_panel(
                    right,
                    r_right,
                    title="Three-Layer RUA (VegaML 1.5 + Sys2)",
                    lamp_text=lamp_t,
                    lamp_color=lamp_c,
                    hud_lines=[
                        f"L1:{rf.snapshot.active_skill} xy=({right.arena.robot_xy_yaw()[0]:.2f},{right.arena.robot_xy_yaw()[1]:.2f}) L2:{last_dec.latency_ms:.2f}ms",
                        f"L2 cancel_p={last_dec.cancel_prob:.2f} derate={last_dec.derate_level.value} | L3 wakeups={planner.wakeup_count}",
                    ],
                    main_rgb=rf.main_rgb,
                    wrist_rgb=rf.wrist_rgb,
                )
                frames_out.append(np.concatenate([lp, rp], axis=1))

        with imageio.get_writer(str(out_path), fps=25, codec="libx264", quality=8) as writer:
            for fr in frames_out:
                writer.append_data(fr)
        return out_path
    finally:
        r_left.close()
        r_right.close()
        left.close()
        right.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render side-by-side RUA comparison MP4")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("experiments/rua_infra/artifacts"))
    parser.add_argument("--out", type=Path, default=Path("experiments/rua_infra/artifacts/rua_comparison_demo.mp4"))
    parser.add_argument("--ticks", type=int, default=180)
    args = parser.parse_args()
    mp4 = render_comparison_video(artifacts_dir=args.artifacts_dir, out_mp4=args.out, ticks=args.ticks)
    print(f"Rendered comparison video -> {mp4} ({mp4.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
