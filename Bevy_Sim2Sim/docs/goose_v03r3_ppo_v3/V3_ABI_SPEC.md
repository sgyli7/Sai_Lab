# Goose V0.3R3 280 — V3 Unified 100 Hz Terrain-Aware ABI Specification

**Status:** Phase 0A Active (`V3_ABI_VERSION = 3`)  
**Architecture Decision:** [ADR_RUA_ARCHITECTURE.md](ADR_RUA_ARCHITECTURE.md) — **RUA (Streaming Generalist Foundation Model Brain, ~5–15 Hz) + V3 Perceptive PPO Cerebellum (50 Hz policy / 100 Hz implicit-PD physics)**; teleop/imitation-learning VLA is deprecated as a mainline direction.  
**Source of truth:** `experiments/goose_v03_ppo/v3/abi.py` (Python), `experiments/goose_v03_ppo/v3/runtime/dual_runner.py` (RUA / 3C runtime), and `Bevy_Sim2Sim/crates/modules/robot/src/goose/` (Rust/Bevy/Rapier).  
**Frozen Plant References (READ-ONLY):** `Bevy_Sim2Sim/artifacts/goose_v03r3_280_handoff_20261130/bundle/sailab/{light,heavy}/{robot.xml,contract.json,drive.py}`.

---

## 1. Timing, Solver & 100 Hz Implicit-PD Contract

| Constant | Value | Meaning |
|---|---:|---|
| `V3_ABI_VERSION` | `3` | ABI schema version |
| `V3_PHYSICS_DT` | `0.010` s (`100 Hz`) | Physics integration timestep (MuJoCo / MJWarp / Rapier) |
| `V3_POLICY_DT` | `0.020` s (`50 Hz`) | Actor / CerebellumController control period |
| `V3_SUBSTEPS` | `2` | Physics substeps per 50 Hz policy tick (`2 * 0.010 = 0.020 s`) |
| `V3_IMPLICIT_KD` | `True` | Derivative gain `kd` moved into implicit `dof_damping` with `integrator="implicitfast"` |

### Why `V3_IMPLICIT_KD = True` at 100 Hz
On the frozen 200 Hz plant (`dt = 0.005 s`), `beak_input_rotor` (`axis 5`, `M_55 = 0.000408 kg*m^2`, `kp = 20.0`, `kd = 0.25`) already has an explicit-`kd` discrete instability pole (`max|eig| = 2.9399`). At `100 Hz` (`dt = 0.010 s`), explicit `kd` puts `beak_input_rotor` at `max|eig| = 9.3202`.  
Moving `kd` for all 18 joints into MuJoCo's implicit `dof_damping` (`dof_damping_eff = base_damping + kd_contract`, `drive.kd = 0.0`) under `implicitfast` (matching Rapier's implicit joint motor damping) makes **all 18 joints** unconditionally stable (`max|eig| < 1.0`, `beak_input_rotor = 0.3740`, `ankle_roll = 0.8099`, max across all 18 joints `= 0.9950`).  
In addition, `mjDSBL_MULTICCD` is cleared (`multiccd` enabled) with `margin = 0.0` on all terrain geoms so `BOX`, `ROTATED RAMP`, and `TRIMESH` terrains preserve full 4-corner multi-point sole contacts (`8` sole contacts at `stand`, matching `plane`).

---

## 2. Joint Ordering (`V3_N_JOINTS = 18`)

Identical to the frozen Goose V0.3R3 280 order (`V3_JOINT_ORDER`):

| Axis | Name | `kp` (Nm/rad) | `kd` (Nm*s/rad) | Base `dof_damping` | Effective Implicit `dof_damping` | Hard Range (rad) | Command Range (rad) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `neck_yaw` | 25.0 | 0.400 | 0.010 | 0.410 | `[-0.50, 0.50]` | `[-0.50, 0.50]` |
| 1 | `neck_pitch` | 80.0 | 1.200 | 0.015 | 1.215 | `[-0.46, 1.00]` | `[-0.46, 1.00]` |
| 2 | `neck_mid_pitch` | 80.0 | 1.200 | 0.015 | 1.215 | `[-0.45, 0.20]` | `[-0.45, 0.20]` |
| 3 | `head_pitch` | 20.0 | 0.250 | 0.010 | 0.260 | `[-1.60, 0.50]` | `[-1.60, 0.50]` |
| 4 | `head_roll` | 2.0 | 0.025 | 0.010 | 0.035 | `[-0.60, 0.40]` | `[-0.60, 0.40]` |
| 5 | `beak_input_rotor` | 20.0 | 0.250 | 0.001 | 0.251 | `[-1.498259, 0.0]` | `[-1.498259, 0.0]` |
| 6 | `right_hip_yaw` | 25.0 | 0.040 | 0.010 | 0.050 | `[-0.55, 0.25]` | `[-0.55, 0.25]` |
| 7 | `right_hip_roll` | 120.0 | 0.200 | 0.020 | 0.220 | `[-0.19, 0.44]` | `[-0.19, 0.44]` |
| 8 | `right_hip_pitch` | 120.0 | 0.200 | 0.020 | 0.220 | `[-2.85, 1.20]` | `[-2.85, 1.20]` |
| 9 | `right_knee_pitch` | 120.0 | 0.200 | 0.020 | 0.220 | `[0.00, 1.99]` | `[0.00, 1.99]` |
| 10 | `right_ankle_pitch` | 100.0 | 0.150 | 0.020 | 0.170 | `[-0.91, 0.61]` | `[-0.91, 0.61]` |
| 11 | `right_ankle_roll` | 60.0 | 0.100 | 0.015 | 0.115 | `[-0.436332, 0.436332]` | `[-0.418879, 0.418879]` |
| 12 | `left_hip_yaw` | 25.0 | 0.040 | 0.010 | 0.050 | `[-0.25, 0.55]` | `[-0.25, 0.55]` |
| 13 | `left_hip_roll` | 120.0 | 0.200 | 0.020 | 0.220 | `[-0.44, 0.19]` | `[-0.44, 0.19]` |
| 14 | `left_hip_pitch` | 120.0 | 0.200 | 0.020 | 0.220 | `[-1.20, 2.85]` | `[-1.20, 2.85]` |
| 15 | `left_knee_pitch` | 120.0 | 0.200 | 0.020 | 0.220 | `[-1.99, 0.00]` | `[-1.99, 0.00]` |
| 16 | `left_ankle_pitch` | 100.0 | 0.150 | 0.020 | 0.170 | `[-0.61, 0.91]` | `[-0.61, 0.91]` |
| 17 | `left_ankle_roll` | 60.0 | 0.100 | 0.015 | 0.115 | `[-0.436332, 0.436332]` | `[-0.418879, 0.418879]` |

---

## 3. Observation Tensor (`V3_OBS_DIM = 458`, `float32`)

Total dimension `458 = 256 + 14 + 1 + 187`:

| Slice | Width | Segment | Details |
|---|---:|---|---|
| `[0:256]` | `256` | `proprio_history` | `4` frames x `64` dims, **oldest-first** (`[0:64]` oldest .. `[192:256]` newest) |
| `[256:270]` | `14` | `v3_command` | Current high-level task command vector (from 3C operator or ~5–15 Hz RUA brain) |
| `[270:271]` | `1` | `extero_valid` | `1.0` when height-scan is active, `0.0` during blind dropout |
| `[271:458]` | `187` | `height_scan` | `17 x 11` floor height-scan relative to `root_z` (`0.0` when `extero_valid == 0.0`) |

### 3.1 Single Proprioception Frame (`V3_FRAME_DIM = 64`)
| Offset in Frame | Width | Field | Definition |
|---|---:|---|---|
| `0:3` | `3` | `proj_grav` | `[0, 0, -1]` rotated into torso body frame from `root_quat` (`wxyz`) |
| `3:6` | `3` | `ang_vel` | Torso body-frame angular velocity `qvel[3:6]` (rad/s) |
| `6:24` | `18` | `qpos_rel` | `qpos[qpos_adr] - neutral` (rad) |
| `24:42` | `18` | `qvel` | Joint velocities `qvel[qvel_adr]` (rad/s) |
| `42:60` | `18` | `prev_act` | Encoded previous target in `[-1, 1]` (`ActionMap.encode(last_targets)`); newest frame is `obs[234:252]` |
| `60:62` | `2` | `gait_clock` | `[sin(phase), cos(phase)]` during cyclic locomotion; `[0.0, 1.0]` when non-cyclic |
| `62:64` | `2` | `foot_contact` | `[left_contact, right_contact]` in `{0.0, 1.0}` (`1.0` when vertical/normal foot load `> 5.0 N`) |

### 3.2 `v3_command` (`V3_COMMAND_DIM = 14`, slice `[256:270]`)
| Index in Command | Obs Index | Name | Unit / Domain |
|---:|---:|---|---|
| `0` | `256` | `vx` | Forward body velocity target (m/s) |
| `1` | `257` | `vy` | Lateral body velocity target (m/s) |
| `2` | `258` | `vyaw` | Yaw angular rate target (rad/s) |
| `3` | `259` | `target_com_height` | Target CoM height above local support surface (m; nominal `0.326 m`) |
| `4..9` | `260..265` | `upper_6dof` | `(neck_yaw, neck_pitch, neck_mid_pitch, head_pitch, head_roll, beak)` (rad); `beak` is index `9` (`obs[265]`) |
| `10` | `266` | `reserved_jump` / `target_torso_pitch_rad` | Reserved scalar (`0.0` default for `standup`/`locomotion`/`run`); carries `target_torso_pitch_rad in [-0.10, +0.65]` rad (`0.0` = upright, XZ mirror sign `+1.0`) in `loco_manip_wbc_v3` (Section 6.7) |
| `11..13` | `267..269` | `mode_onehot` | `[mode_stand, mode_locomotion, mode_standup]` for `V3_MODES = ("stand", "locomotion", "standup")` |

In the RUA + Cerebellum runtime contract, the `~5–15 Hz` **RUA** upper brain supplies local waypoints/yaw (converted by the cerebellum into bounded `vx, vy, vyaw`), crouch height targets (`target_com_height`), `upper_6dof` gaze/head/beak targets, and skill mode requests (`mode_onehot`).

### 3.3 `height_scan` (`V3_HEIGHT_SCAN_DIM = 187`, slice `[271:458]`)
- **Grid Geometry (Ego Yaw Frame):**
  - `NX = 17`: `x_local` from `-0.40` to `+1.20` m in `0.10` m steps (`[-0.40, -0.30, ..., +1.20]`).
  - `NY = 11`: `y_local` from `-0.50` to `+0.50` m in `0.10` m steps (`[-0.50, -0.40, ..., +0.50]`).
  - **Flattening Order:** Row-major `(NX, NY)` (`index = ix * 11 + iy`, `ix` outer, `iy` inner).
  - **World Projection:** `world_xy = root_xy + R_z(yaw) @ local_xy`, where `yaw = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))`.
- **Value & Clamping:**
  - `scan = clip(floor_hit_z - root_z, -1.0, +0.6)` m.
  - Over gaps, trenches, or ray misses: strictly **`-1.0` m**.
  - **Blind Masking:** When `extero_valid == 0.0`, all `187` elements are strictly zeroed to **`0.0`**.
- **Overhang Isolation:**
  - All walkable floor/step/ramp/cobble/wall terrain geoms belong to `V3_TERRAIN_FLOOR_GROUP = 1`.
  - Overhead beams (`overhangs`, `0.28-0.38 m` clearance) belong to `V3_TERRAIN_OVERHANG_GROUP = 4`.
  - Downward height-scan raycasts query **only** `V3_TERRAIN_FLOOR_GROUP = 1` (ignoring overhangs and robot geoms).

---

## 4. `V3UnifiedTargets` Action Mapping & Limit Guarantees

- Input: raw policy action `raw` (`[-1, 1]`, 18-D) and observation `obs` (`458-D`).
- Computes desired target around `center = resting_center(spec, knee_bend=0.30)` with `V3_UNIFIED_SCALE`:
  `desired = clamp(center + scale * clamp(raw, -1, 1), cmd_lo, cmd_hi)`
- Smooths from decoded `obs[..., 234:252]`:
  `targets = prev_rad + action_gain * (desired - prev_rad)`
- **Quiet-beak gate:** If `obs[..., 265] == 0.0` (`v3_command[beak] == 0.0`), `targets[..., 5]` is strictly **`0.0`** rad; otherwise clamped within `[V3_BEAK_MIN_RAD, V3_BEAK_MAX_RAD] = [-0.65, 0.0]`.
- **Hardware clamp invariant:** Final output is strictly clamped inside `[cmd_lo, cmd_hi]` and `[hard_lo, hard_hi]` so targets **never** exceed hardware limits.

---

## 5. Safety Invariants & `CerebellumController` Dual-Mode API

- **`V3SafetyConfig`:**
  - `post_stand_all18_rom_tol = 0.001 rad`
  - `kipup_passive_rom_tol = 0.025 rad`
  - `head_beak_sustained_force_n = 5.0 N` over `50 ms` (`5` substeps at 100 Hz) post-rise
  - `max_positive_mech_power_w = 750.0 W`
  - `thermal_warn_threshold = 0.75`, `thermal_limit_threshold = 0.85`
  - `max_target_delta_rad = 0.15 rad/tick`
  - `self_penetration_tol_m = -1e-6 m`
- **`CerebellumController` (Dual-Mode Upper Interface: 3C + RUA):**
  - **3C Velocity Mode:** `step_velocity(sensors, vx=..., vy=..., vyaw=..., target_com_height=..., upper_6dof=...)` (`control_api_mode == "velocity_3c"`).
  - **RUA Waypoint Closed-Loop Mode:**
    - Core ABI controller (`v3/abi.py`): `step_waypoint(sensors, dx_local=..., dy_local=..., dyaw_local=..., target_com_height=..., upper_6dof=...)` converts RUA local `(dx_local, dy_local, dyaw_local)` into bounded `(vx, vy, vyaw)` (`"locomotion"` outside deadband, `"stand"` with zero velocities inside arrival deadband).
    - Python RUA runtime aliases (`v3/runtime/dual_runner.py`, `DualPolicyCerebellumRunner`): `step_rua_waypoint(...)` and `step_world_rua_waypoint(...)` (alongside `step_waypoint(...)` / `step_world_waypoint(...)`), tagging `tel.extra["upper_layer"] = "RUA"`.
  - **Auto-StandUp:** Sustained `up_z < 0.55` (`10` ticks) automatically engages `standup` mode (`control_api_mode == "auto_standup"`, `kipup_passive_rom_tol = 0.025 rad`, head+beak protection `< 5.0 N`) until `up_z >= 0.94` settles (`25` ticks).
- **RUA Waypoint Code-Level Compatibility Aliases (`experiments/goose_v03_ppo/v3/abi.py`):**
  Although Sai Lab has replaced VLA with **RUA** at the architecture level (see [ADR_RUA_ARCHITECTURE.md](ADR_RUA_ARCHITECTURE.md)), the following existing ABI identifiers remain unchanged in `v3/abi.py` as backward-compatible aliases for RUA closed-loop waypoint control so Python/Rust implementations stay 100% compatible:
  - `V3Telemetry.control_api_mode == "vla_waypoint"` — mode string emitted by `CerebellumController.step_waypoint(...)` (alongside `"velocity_3c"` and `"auto_standup"`).
  - `V3SafetyConfig.vla_waypoint_gains = (1.0, 1.0, 1.2)` — `(kx, ky, kyaw)` proportional waypoint gains.
  - `V3SafetyConfig.vla_max_vel = (0.60, 0.35, 1.0)` — `(vx_max, vy_max, vyaw_max)` velocity clamps (`m/s`, `m/s`, `rad/s`).
  - `V3SafetyConfig.vla_arrival_tol_m = 0.04` — local `xy` arrival deadband (`hypot(dx_local, dy_local) < 0.04`).
  - `V3SafetyConfig.vla_yaw_tol_rad = 0.05` — local yaw arrival deadband (`abs(dyaw_local) < 0.05`).

## 6. Outer Runtime Protocol & API Upgrades (Three-Layer RUA / System 1.5 / ROS 2 Action Interface)

Outer runtime protocol and API architecture across Python (`experiments/goose_v03_ppo/v3/runtime/`) and Rust (`Bevy_Sim2Sim/crates/modules/{robot,simulation}/src/goose/`), implementing the 6 upgrades in lockstep while leaving all frozen ONNX policy internals untouched.

- **Strict ABI Isolation Guarantee:** All 6 upgrades live strictly in the outer runtime shell. The frozen `458-D -> 18-D` ONNX policy ABI (`V3_ABI_VERSION = 3`, `100 Hz` implicit-PD physics, `50 Hz` policy cadence, per-joint actuator torque limits `0.18–27.0 Nm` per `contract.rs`, `V3_HEIGHT_SCAN_NX = 17`, `V3_HEIGHT_SCAN_NY = 11`) and backward-compatible `vla_*` aliases remain **100% unchanged**, with zero ONNX weight retraining required.

### 6.1 `SkillRegistry` (Extensible N-Skill Hot-Swap Registry)
- Generalizes `DualPolicyCerebellumRunner` / `V3PolicyRegistry` (`v3/runtime/dual_runner.py`) and Rust `V3PolicySlot` / `GooseDualPolicyController` (`v3_policy.rs`) from hardcoded 2-slot `"standup"` / `"locomotion"` checks to a dynamic N-skill registry without mutating the `3`-way one-hot `obs[267:270]` vector.
- **Canonical Skills:** `"standup"`, `"locomotion"`, `"pickup"`, and reserved `"jump"` slot (`CANONICAL_V3_SKILLS`, cleanly mappable to `ros2_control` `controller_manager` skill hot-swapping from System 1.5 routing; absent optional ONNX files degrade gracefully to `neutral_hold`).
- **Optional Skills (`OPTIONAL_SKILL_RELATIVE_PATHS`):** `"run"` (`run/run_v3.onnx`) and `"loco_manip"` (`wbc/loco_manip_wbc_v3.onnx`) auto-discover when certified and hot-swap cleanly without mutating `CANONICAL_V3_SKILLS`.
- **Preemption Invariant:** Unrecoverable fall/tilt recovery (`"standup"`) retains strict highest priority over all locomotion/run/manipulation/jump skills, forces `obs[266] = 0.0`, and transitions any active goal to `PREEMPTED_BY_STANDUP`.

### 6.2 `cancel_and_hold(reason)` Emergency Hold & Dynamic `DerateLevel`
- **`cancel_and_hold(reason: str)`:** First-class emergency preemption entrypoint (invoked on System 1.5 `CancelGoal`, conformal `OOD / Abstain`, lease timeout, or operator abort). Decelerates body velocity safely into `"stand"`, locks goal status in `SAFE_HOLD` with `reason`, and awaits System 2 replanning or explicit `clear_hold()`.
- **`DerateLevel` Runtime Scaling:** Applied in the runtime control shell without retraining PPO:
  - `NORMAL` (`1.0`): Nominal `(vx, vy, vyaw)` velocity bounds, `effective_max_target_delta_rad = max(0.02, max_target_delta_rad * 1.0)`, `torque_scale = 1.0`.
  - `CAUTIOUS` (`0.6`): `60%` velocity bounds, `max(0.02, max_target_delta_rad * 0.6)` slew clamp, `torque_scale = 0.85`.
  - `CRAWL` (`0.3`): `30%` velocity bounds, `max(0.02, max_target_delta_rad * 0.3)` slew clamp, `torque_scale = 0.70`.
  - `HOLD` (`0.0`): Zero translational/yaw command envelope, `max(0.02, 0.0) = 0.02` settle slew clamp, `torque_scale = 0.70`; forces station-keeping / `SAFE_HOLD`.

### 6.3 ROS 2 Action-Compatible Async `ActionGoal` Shell
- Wraps stateless `step_rua_waypoint(...)` / `CerebellumController.step_waypoint(...)` and skill goal handlers in an asynchronous goal lifecycle API (`send_goal`, `cancel_goal`, `get_feedback`) aligned 1:1 with a ROS 2 Action Server and System 2 event wakeup triggers.
- **Canonical `ActionGoalStatus` Enum:** `IDLE`, `ACTIVE`, `SUCCEEDED`, `CANCELED`, `PREEMPTED_BY_STANDUP`, `SAFE_HOLD`, `ABORTED_SAFETY` (`is_terminal` includes `SUCCEEDED`, `CANCELED`, `PREEMPTED_BY_STANDUP`, `ABORTED_SAFETY`; `SAFE_HOLD` awaits recovery/clear).
- **Feedback Payload:** Standardized residual telemetry (`goal_id`, `status`, `active_skill`, `remaining_xy_m`, `remaining_yaw_rad`, `elapsed_s`, `hold_reason`, optional `pickup_phase`).

### 6.4 Fixed-Schema System 1.5 State Summary JSON (`export_system15_state()`)
- Provides a deterministic, **exact 23-key fixed-order**, constant-size structured JSON export (`schema_version = "goose-v3-sys15-v1"`) tailored for `5–20 Hz` single-forward System 1.5 models (`Clef-2`, `OpenJev-2`, `Laya VegaML`), ROS 2 `/goose/state_summary`, and System 2 wakeup snapshots — omitting noisy raw `18-D` `targets_rad` debug arrays and rejecting non-finite floats.
- **Exact Wire Key Order (`23` top-level keys):**
  `["schema_version", "tick_seq", "sim_time_s", "wall_ts_ms", "goal_id", "goal_status", "active_skill", "policy_mode", "derate_level", "up_z", "com_height_m", "vel_body_mps", "foot_contact", "terrain_summary", "all_safe", "hb_force_n", "max_thermal", "positive_power_w", "rom_ok", "self_pen_ok", "fall_streak_ticks", "lease_remaining_s", "hold_reason"]`
  - `vel_body_mps`: `[vx, vy, vyaw]`; `foot_contact`: `[left_bool, right_bool]`
  - `terrain_summary` (**exact 4 keys** distilled from forward corridor `ix=5..17, iy=2..9` and slope window `ix=4..12, iy=3..8` of the `17 x 11` scan): `["ahead_max_step_m", "ahead_min_drop_m", "slope_deg", "extero_valid"]`

### 6.5 Command Lease Watchdog (`cmd_lease_timeout_s`) & Unified Time Alignment
- **`cmd_lease_timeout_s` (`0.5 s` default; `0.3–0.5 s` envelope):** Deadman watchdog guarding against System 1.5 inference stalls, System 2 wakeup latency spikes, or cross-process IPC dropouts. If valid upper-layer commands lapse past `cmd_lease_timeout_s`, the cerebellum automatically decelerates and enters `SAFE_HOLD` (`hold_reason = "cmd_lease_expired"`).
- **Synchronized Timestamps:** Every `V3Telemetry` and `export_system15_state()` snapshot stamps monotonic `tick_seq`, `0`-indexed simulation `sim_time_s`, and host `wall_ts_ms`, rejecting stale command packets older than `cmd_lease_timeout_s`.

### 6.6 `PickupGoalAdapter` Runtime Wrapper (Legacy Compatibility)
- **Deprecation Note:** Monolithic end-to-end 3-box Pickup PPO (`pickup_v3.onnx`) is **deprecated as a mainline direction** in favor of the general-purpose **HOMIE + FALCON + HiWET RUA Loco-Manipulation WBC (`loco_manip_wbc_v3.onnx`, Section 6.7)**. `PickupGoalAdapter` and the canonical `"pickup"` registry slot remain supported strictly for backward compatibility with existing callers and tests.
- Sibling high-level adapter alongside `step_rua_waypoint` translating compact cargo goals (`operation: "pick" | "place" | "stand_only"`, local cargo target `(x, y, z, yaw)`, `cargo_kind: "standard" | "blue" | "red"`, `grasp_toggle: bool`) into `50 Hz` `v3_command` tuples `(vx, vy, vyaw, target_com_height, upper_6dof[6])` for the legacy `"pickup"` slot (`TAB_LOCAL_OFFSETS`, `V3_PICKUP_NOMINAL_COM_H = 0.326`, `V3_PICKUP_SQUAT_COM_H = 0.148`, default standoff `0.245 m`, lifted threshold `0.25 m`).
- **Canonical `PickupPhase` Feedback States:** `APPROACHING`, `SQUATTING`, `GRASPED`, `LIFTED`, `PLACED`, `DROPPED`.

### 6.7 HOMIE + FALCON + HiWET RUA Loco-Manipulation WBC (`loco_manip_wbc_v3`)
- **Architecture Pivot:** Replaces monolithic end-to-end Pickup PPO with a general-purpose whole-body loco-manipulation cerebellum (`experiments/goose_v03_ppo/v3/wbc/`, optional skill slot `"loco_manip": ("wbc", "loco_manip_wbc_v3.onnx")`) while keeping the frozen `458-D -> 18-D` ONNX ABI (`V3_ABI_VERSION = 3`), `CANONICAL_V3_SKILLS`, and `goose-v3-sys15-v1` (`23+4` keys) **100% unchanged**.
- **Zero-Break `obs[266]` (`cmd[10]`) Torso Pitch Channel:**
  - `obs[266]` (`cmd[10]`, previously `reserved_jump = 0.0`) carries **`target_torso_pitch_rad in [-0.10, +0.65]` rad** (`0.0` = upright; `V3_MIRROR_COMMAND_SIGNS[10] == +1.0` already matches XZ mirror symmetry) when executing `loco_manip_wbc_v3`.
  - `DualPolicyCerebellumRunner` forwards optional `target_torso_pitch_rad` (clamped into `[-0.10, +0.65]` rad when specified) without altering the default `0.0` behavior for `"standup"`, `"locomotion"`, and `"run"`, and forcibly zeroes `obs[266] = 0.0` under `SAFE_HOLD`, `DerateLevel.HOLD`, or `"standup"` preemption.
- **Decoupled Whole-Body Action Mapping (`V3LocoManipTargets`, baked into `loco_manip_wbc_v3.onnx`):**
  - **Deterministic Upper 6-DOF (`targets[0:6]`):** Computed **100% deterministically** from `obs[260:266]` (`raw[0:6]` ignored — zero RL exploration noise), driven at `50 Hz` by **HiWET** damped-least-squares Jacobian IK (`v3/wbc/ik.py`) + gravity-compensation feedforward (`supported_torque / kp`), with slew limiting (`upper_gain = 0.55`, `|delta| <= 0.14 rad/tick`), strict hardware/command clamps, and quiet-beak gating (`beak == 0.0` whenever `cmd[9] == 0.0`).
  - **12-DOF Lower-Body PPO Balance (`targets[6:18]`):** Multi-terrain perceptive PPO balance spanning deep squat (`target_com_height in [0.145, 0.340]` m), active forward torso pitch (`[-0.10, +0.65]` rad), omnidirectional walk, **HOMIE** randomized upper-body pose curriculum, and **FALCON** 3D beak payload (`0..6 N` ~ `0..0.6 kg`) & external wrench (`±4 N`) domain randomization for payload compensation.
- **KMP Stability & Floor-Clearance Clamp:** HiWET IK enforces safe floor clearance (`z >= floor_z + 0.008 m` unless pinching) and `com_support_margin_m` clamping inside the support polygon, surfacing `reach_saturated` and `stability_clamped` flags cleanly rather than risking falls.
- **Downward `BeakEEGoal` Contract (`v3/runtime/protocol.py`):**
  - Frozen dataclass `BeakEEGoal(target_pos_xyz, target_pitch_rad, target_yaw_rad, beak_aperture_rad, frame="world_stabilized"|"torso", grip_torque_limit_nm)` validating finite coordinates, operational beak range `[-0.65, 0.0]` rad (`0.0` = quiet closed), valid reference frame, and STS3250 grip torque cap `(0.0, 4.9]` Nm (default continuous `1.6` Nm).
- **Additive Upward Feedback (`LocoManipFeedback` & `export_loco_manip_state(...)`):**
  - Leaves `goose-v3-sys15-v1` (`SYSTEM15_TOP_LEVEL_KEYS`, exact `23+4` keys) **100% untouched**.
  - Emits deterministic, NaN-free sideband JSON (`schema_version = "goose-v3-loco-manip-v1"`, time-aligned via `tick_seq`, `sim_time_s`, `wall_ts_ms`) exposing exact upward manipulation telemetry:
    `["schema_version", "tick_seq", "sim_time_s", "wall_ts_ms", "beak_ee_pos_local", "beak_ee_err_m", "reach_saturated", "stability_clamped", "com_support_margin_m", "beak_aperture_rad", "beak_pad_contact", "estimated_payload_kg"]`.

### 6.8 Rollout & Verification Status
1. **Skill Training & Certification:** Certified canonical `standup_v3.onnx` and `locomotion_v3.onnx` promoted identically across Win11 & WSL2; Wave 4 training refines `host_v3_s10`, `walk_v3_s9`, and optional `run_v3_s2` while monolithic Pickup PPO is superseded by Track 2 `loco_manip_wbc_v3` (`v3/wbc/`).
2. **Python Runtime Implementation (`experiments/goose_v03_ppo/v3/runtime/`):** Implemented Sections 6.1–6.7 in `protocol.py`, `dual_runner.py`, and `teleop.py` (including optional `"run"` and `"loco_manip"` slots, `BeakEEGoal`, `LocoManipFeedback`, `export_loco_manip_state(...)`, and `obs[266]` `target_torso_pitch_rad` forwarding); verified across Win11 & WSL2 `pytest` (`OMP=1`).
3. **Rust/Bevy Implementation (`Bevy_Sim2Sim/crates/modules/{robot,simulation}/src/goose/`):** Mirrored identical `SkillRegistry`, `DerateLevel`, `ActionGoal`, `export_system15_state()` (`23+4` wire order), lease watchdog, and `PickupGoalAdapter` in `outer_protocol.rs`, `v3_policy.rs`, `runtime.rs`, `contract.rs`, and `mod.rs`; verified via `cargo fmt --all -- --check` and Colab `CPU_HIGHMEM` `cargo test --locked --workspace` (`283 passed`) + `check_structure`.
