"""Native Win11 GLFW Tactical Cockpit for Three-Layer RUA Validation.

Features:
- 3rd-person damped follow camera + top-right GPU-rendered ``main_camera`` and
  ``wrist_camera`` PiP viewports.
- Live 3-layer HUD (Layer 1 active skill/clamp forces, Layer 2 System 1.5
  latency/cancel_prob/DerateLevel/OOD lamp, Layer 3 System 2 wakeup log).
- Live fault torture hotkeys:
  * 1 / 2 / 3 : Mission presets (Pickup+Crawl / Stairs40 / Flat Drive)
  * K         : Inject box XY shift (+4.5 cm, +5.5 cm)
  * U         : Inject cargo bay unclamp fault
  * O         : Cycle terrain anomaly (riser_60mm -> roadblock -> clear)
  * Space     : Toggle manual SAFE_HOLD
  * W/S/A/D   : Manual velocity override
  * R         : Reset arena & planner mission
  * Esc       : Exit cleanly
"""

from __future__ import annotations

import os

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from ..adapters import ArenaConfig, Sai001Adapter
from ..core.bus import System2WakeupQueue
from ..core.protocol import ActionGoal, ActionGoalStatus, DerateLevel
from ..eval_closed_loop import _dispatch_primitive, _execute_primitives
from ..core.protocol import System2CommandPrimitive
from ..system15 import RuleSafetyBaseline, System15Backend, VegaMLConformalBackend
from ..system2 import System2Planner


def _build_default_sys15(artifacts_dir: Path) -> System15Backend:
    onnx_p = artifacts_dir / "vegaml_sys15_edge.onnx"
    cal_p = artifacts_dir / "vegaml_cal.json"
    if onnx_p.is_file() and cal_p.is_file():
        return VegaMLConformalBackend(onnx_p, cal_p)
    return RuleSafetyBaseline()


class _FollowCam:
    def __init__(self) -> None:
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance = 1.45
        self.cam.azimuth = 135.0
        self.cam.elevation = -22.0
        self.lookat = np.array([0.2, 0.0, 0.22], dtype=np.float64)

    def update(self, target_xyz: np.ndarray, *, alpha: float = 0.14) -> None:
        self.lookat = (1.0 - alpha) * self.lookat + alpha * np.asarray(target_xyz, dtype=np.float64)
        self.cam.lookat[:] = self.lookat


def run_tactical_cockpit(
    *,
    artifacts_dir: Path | str = Path("experiments/rua_infra/artifacts"),
    system2_mode: str = "auto",
    preset: str = "composite_full",
    width: int = 1360,
    height: int = 800,
    smoke_ticks: int | None = None,
    headless: bool = False,
    visible_smoke: bool = False,
) -> dict[str, Any]:
    art = Path(artifacts_dir)
    sys15 = _build_default_sys15(art)
    planner = System2Planner(mode=system2_mode)
    wakeup_q = System2WakeupQueue(min_cooldown_s=1.2)
    adapter = Sai001Adapter(
        arena_config=ArenaConfig(preset=preset),
        enable_cameras=True,
        camera_size=(128, 128),
        camera_stride_ticks=3,
        cmd_lease_timeout_s=2.5,
        verify_hashes=False,
    )

    glfw_initialized = False
    try:
        frame = adapter.reset()
        last_dec = sys15.predict_single_forward(frame)
        anomaly_cycle = ("riser_60mm", "roadblock", "clear")
        anomaly_idx = 0
        auto_s2_enabled = True
        pending_s2_queue: list[System2CommandPrimitive] = []

        def _step_tick(tk: int) -> tuple[Any, Any]:
            nonlocal last_dec
            adapter.refresh_lease()
            fr = adapter.step()
            if pending_s2_queue and adapter.goal_status == ActionGoalStatus.SUCCEEDED:
                _dispatch_primitive(adapter, pending_s2_queue.pop(0))
            if tk % 3 == 0:
                last_dec = sys15.predict_single_forward(fr)
                if auto_s2_enabled and (last_dec.should_cancel or last_dec.ood_abstain):
                    if adapter.goal_status == ActionGoalStatus.ACTIVE and adapter.active_skill != "stairs_60_up":
                        adapter.cancel_and_hold(f"sys15:{last_dec.reason}")
                        ev = wakeup_q.trigger(
                            trigger_kind="OOD_ABSTAIN" if last_dec.ood_abstain else "SAFE_HOLD",
                            reason=last_dec.reason,
                            frame=fr,
                            decision=last_dec,
                        )
                        if ev is not None:
                            plan = planner.plan_on_wakeup(ev)
                            _execute_primitives(adapter, plan.primitives, pending_s2_queue)
            return fr, last_dec

        if headless:
            n_ticks = int(smoke_ticks or 60)
            adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="headless_smoke", dx_local=1.0))
            for tk in range(n_ticks):
                if tk == 20:
                    adapter.arena.inject_terrain_anomaly("roadblock", ahead_dist_m=0.48)
                frame, last_dec = _step_tick(tk)
            stats = adapter.step_timing_stats_ms()
            return {
                "mode": "headless",
                "ticks": n_ticks,
                "sys15_backend": sys15.name,
                "sys15_last_ms": round(last_dec.latency_ms, 3),
                "step_p99_ms": round(stats["p99_ms"], 3),
                "system2_wakeups": planner.wakeup_count,
                "all_safe": frame.snapshot.all_safe,
            }

        import glfw

        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        glfw_initialized = True

        window = None
        mjr_ctx = None
        window_visible = False
        try:
            want_visible = (smoke_ticks is None) or bool(visible_smoke)
            glfw.default_window_hints()
            glfw.window_hint(glfw.SAMPLES, 4)
            glfw.window_hint(glfw.VISIBLE, glfw.TRUE if want_visible else glfw.FALSE)
            glfw.window_hint(glfw.FOCUSED, glfw.TRUE if want_visible else glfw.FALSE)
            glfw.window_hint(glfw.AUTO_ICONIFY, glfw.FALSE)
            window = glfw.create_window(
                int(width),
                int(height),
                "Sai001 Three-Layer RUA Tactical Cockpit",
                None,
                None,
            )
            if window is None:
                raise RuntimeError("glfw.create_window returned None")
            if want_visible:
                glfw.show_window(window)
                glfw.focus_window(window)
            window_visible = bool(glfw.get_window_attrib(window, glfw.VISIBLE) == glfw.TRUE)
            if want_visible and not window_visible:
                raise RuntimeError("GLFW window failed to become visible")
            glfw.make_context_current(window)
            glfw.swap_interval(1)

            scene = mujoco.MjvScene(adapter.model, maxgeom=10000)
            opt = mujoco.MjvOption()
            mjr_ctx = mujoco.MjrContext(adapter.model, mujoco.mjtFontScale.mjFONTSCALE_100)
            follow = _FollowCam()

            cam_main = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam_main)
            cam_main.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam_main.fixedcamid = 0

            cam_wrist = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam_wrist)
            cam_wrist.type = mujoco.mjtCamera.mjCAMERA_FIXED
            cam_wrist.fixedcamid = 1

            mouse = {"left": False, "right": False, "x": 0.0, "y": 0.0, "init": False}
            pressed_keys: set[int] = set()
            pending_actions: list[str] = []

            def on_key(_win: Any, key: int, _sc: int, action: int, _mods: int) -> None:
                if action == glfw.PRESS:
                    pressed_keys.add(key)
                    if key == glfw.KEY_ESCAPE:
                        glfw.set_window_should_close(window, True)
                    elif key == glfw.KEY_1:
                        pending_actions.append("MISSION_PICK")
                    elif key == glfw.KEY_2:
                        pending_actions.append("MISSION_STAIRS")
                    elif key == glfw.KEY_3:
                        pending_actions.append("MISSION_FLAT")
                    elif key == glfw.KEY_K:
                        pending_actions.append("FAULT_BOX")
                    elif key == glfw.KEY_U:
                        pending_actions.append("FAULT_UNCLAMP")
                    elif key == glfw.KEY_O:
                        pending_actions.append("FAULT_ANOMALY")
                    elif key == glfw.KEY_SPACE:
                        pending_actions.append("TOGGLE_HOLD")
                    elif key == glfw.KEY_R:
                        pending_actions.append("RESET")
                elif action == glfw.RELEASE:
                    pressed_keys.discard(key)

            def on_mouse_btn(win: Any, button: int, action: int, _mods: int) -> None:
                is_p = action == glfw.PRESS
                if button == glfw.MOUSE_BUTTON_LEFT:
                    mouse["left"] = is_p
                elif button == glfw.MOUSE_BUTTON_RIGHT:
                    mouse["right"] = is_p
                cx, cy = glfw.get_cursor_pos(win)
                mouse["x"], mouse["y"], mouse["init"] = float(cx), float(cy), True

            def on_cursor(_win: Any, xpos: float, ypos: float) -> None:
                if not mouse["init"]:
                    mouse["x"], mouse["y"], mouse["init"] = xpos, ypos, True
                    return
                dx, dy = xpos - mouse["x"], ypos - mouse["y"]
                mouse["x"], mouse["y"] = xpos, ypos
                if mouse["left"]:
                    follow.cam.azimuth -= 0.25 * dx
                    follow.cam.elevation = float(np.clip(follow.cam.elevation - 0.25 * dy, -85.0, 20.0))
                elif mouse["right"]:
                    follow.cam.distance = float(np.clip(follow.cam.distance * (1.0 + 0.005 * dy), 0.4, 5.0))

            def on_scroll(_win: Any, _dx: float, dy: float) -> None:
                follow.cam.distance = float(np.clip(follow.cam.distance * (0.92 if dy > 0 else 1.08), 0.4, 5.0))

            glfw.set_key_callback(window, on_key)
            glfw.set_mouse_button_callback(window, on_mouse_btn)
            glfw.set_cursor_pos_callback(window, on_cursor)
            glfw.set_scroll_callback(window, on_scroll)

            # Start default mission when smoke testing or launching
            adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="cockpit_boot", dx_local=1.5))
            tk = 0
            while not glfw.window_should_close(window):
                glfw.poll_events()
                while pending_actions:
                    act = pending_actions.pop(0)
                    if act == "RESET":
                        frame = adapter.reset()
                        planner.reset_mission()
                        anomaly_idx = 0
                    elif act == "MISSION_PICK":
                        frame = adapter.reset()
                        planner.reset_mission()
                        adapter.send_goal(ActionGoal(skill="pickup_and_clamp", goal_id="pick_mission", timeout_s=60.0))
                    elif act == "MISSION_STAIRS":
                        adapter.clear_hold()
                        adapter.send_goal(ActionGoal(skill="stairs_40", goal_id="stairs_mission", dx_local=1.5, timeout_s=25.0))
                    elif act == "MISSION_FLAT":
                        adapter.clear_hold()
                        adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="flat_mission", dx_local=1.8, timeout_s=20.0))
                    elif act == "FAULT_BOX":
                        adapter.arena.inject_box_shift(0.045, 0.055)
                    elif act == "FAULT_UNCLAMP":
                        adapter.arena.inject_unclamp_fault(not adapter.arena.unclamp_fault_active)
                    elif act == "FAULT_ANOMALY":
                        mode_a = anomaly_cycle[anomaly_idx % len(anomaly_cycle)]
                        anomaly_idx += 1
                        adapter.arena.inject_terrain_anomaly(mode_a, ahead_dist_m=0.48)
                    elif act == "TOGGLE_HOLD":
                        if adapter.goal_status == ActionGoalStatus.SAFE_HOLD:
                            adapter.clear_hold()
                        else:
                            adapter.cancel_and_hold("operator_hold")

                # Manual WASD shortcut override
                if glfw.KEY_W in pressed_keys:
                    adapter.clear_hold()
                    adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="manual_w", dx_local=0.6))
                elif glfw.KEY_A in pressed_keys:
                    adapter.clear_hold()
                    adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="manual_a", dx_local=0.3, dyaw_local=0.5))
                elif glfw.KEY_D in pressed_keys:
                    adapter.clear_hold()
                    adapter.send_goal(ActionGoal(skill="flat_drive", goal_id="manual_d", dx_local=0.3, dyaw_local=-0.5))

                frame, last_dec = _step_tick(tk)
                tk += 1

                # Render 3rd-person + dual PiP cameras directly on OpenGL
                # CRITICAL: adapter.step() invokes offscreen mujoco.Renderer, so restore window context!
                glfw.make_context_current(window)
                fb_w, fb_h = glfw.get_framebuffer_size(window)
                fb_w, fb_h = max(1, fb_w), max(1, fb_h)
                follow.update(adapter.data.xpos[adapter.arena.chassis_id])

                main_vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
                mujoco.mjv_updateScene(adapter.model, adapter.data, opt, None, follow.cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
                mujoco.mjr_render(main_vp, scene, mjr_ctx)

                pip_w, pip_h = max(160, fb_w // 5), max(120, fb_h // 5)
                vp_main_cam = mujoco.MjrRect(fb_w - pip_w - 14, fb_h - pip_h - 14, pip_w, pip_h)
                mujoco.mjv_updateScene(adapter.model, adapter.data, opt, None, cam_main, mujoco.mjtCatBit.mjCAT_ALL, scene)
                mujoco.mjr_render(vp_main_cam, scene, mjr_ctx)

                vp_wrist_cam = mujoco.MjrRect(fb_w - pip_w - 14, fb_h - 2 * pip_h - 28, pip_w, pip_h)
                mujoco.mjv_updateScene(adapter.model, adapter.data, opt, None, cam_wrist, mujoco.mjtCatBit.mjCAT_ALL, scene)
                mujoco.mjr_render(vp_wrist_cam, scene, mjr_ctx)

                snap = frame.snapshot
                sb = frame.sideband
                lamp = (
                    "RED [SAFE_HOLD + OOD]"
                    if (snap.goal_status == "SAFE_HOLD" or last_dec.ood_abstain)
                    else ("AMBER [DERATED]" if snap.derate_level != "NORMAL" else "GREEN [NOMINAL]")
                )
                s2_str = (
                    f"wakeups={planner.wakeup_count} tok={planner.total_completion_tokens} "
                    f"last={planner.last_plan.primitives[-1].primitive if (planner.last_plan and planner.last_plan.primitives) else 'idle'}"
                )
                hud_left = (
                    f"STATUS: {lamp}\n"
                    f"L1 Cerebellum : skill={snap.active_skill} goal={snap.goal_status} up_z={snap.up_z:.3f}\n"
                    f"L1 Cargo/Pads : secured={sb.cargo_secured if sb else False} pads={sb.clamp_pad_forces_n if sb else (0,0)}\n"
                    f"L2 System 1.5 : {sys15.name} ({last_dec.latency_ms:.2f} ms) cancel_p={last_dec.cancel_prob:.2f}\n"
                    f"L2 Conformal  : derate={last_dec.derate_level.value} ood={last_dec.ood_score:.2f} set={list(last_dec.conformal_set)}\n"
                    f"L3 System 2   : {s2_str}"
                )
                hud_bottom = (
                    "[1]Pick+Crawl  [2]Stairs40  [3]FlatDrive  [K]BoxShift  [U]Unclamp  [O]Step60/Roadblock  [Space]Hold  [R]Reset  [Esc]Quit"
                )
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, main_vp, hud_left, "", mjr_ctx)
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, main_vp, hud_bottom, "", mjr_ctx)
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp_main_cam, "main_camera", "", mjr_ctx)
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, vp_wrist_cam, "wrist_camera", "", mjr_ctx)

                glfw.swap_buffers(window)
                if smoke_ticks is not None and tk >= smoke_ticks:
                    break

            stats = adapter.step_timing_stats_ms()
            return {
                "mode": "glfw_windowed" if smoke_ticks is None else ("glfw_visible_smoke" if visible_smoke else "glfw_smoke"),
                "ticks": tk,
                "window_visible": window_visible,
                "sys15_backend": sys15.name,
                "sys15_last_ms": round(last_dec.latency_ms, 3),
                "step_p99_ms": round(stats["p99_ms"], 3),
                "system2_wakeups": planner.wakeup_count,
                "all_safe": frame.snapshot.all_safe,
            }
        finally:
            if window is not None:
                try:
                    glfw.make_context_current(window)
                except Exception:
                    pass
            if mjr_ctx is not None:
                mjr_ctx.free()
            if window is not None:
                glfw.destroy_window(window)
    finally:
        adapter.close()
        if glfw_initialized:
            import glfw

            glfw.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sai001 Three-Layer RUA Tactical Cockpit")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("experiments/rua_infra/artifacts"))
    parser.add_argument("--system2", choices=("auto", "colab_tunnel", "local_llama", "deterministic"), default="auto")
    parser.add_argument("--preset", default="composite_full")
    parser.add_argument("--smoke-ticks", type=int, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--visible-smoke", action="store_true")
    args = parser.parse_args()

    res = run_tactical_cockpit(
        artifacts_dir=args.artifacts_dir,
        system2_mode=args.system2,
        preset=args.preset,
        smoke_ticks=args.smoke_ticks,
        headless=args.headless,
        visible_smoke=args.visible_smoke,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
