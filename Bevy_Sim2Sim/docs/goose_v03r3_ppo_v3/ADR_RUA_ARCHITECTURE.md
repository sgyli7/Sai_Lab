# ADR: RUA (System 2 Brain + System 1.5 Gate) + Goose V3 Perceptive PPO Cerebellum Architecture

**Status:** Accepted (2026-12-16; Three-Layer First-Principles Addendum 2026-12-17; RUA Loco-Manipulation WBC Addendum 2026-12-18)  
**Scope:** Sai Lab embodied control architecture for Goose V0.3R3 280 (`V3_ABI_VERSION = 3`) across Python (`experiments/goose_v03_ppo/v3/`) and Rust/Bevy/Rapier (`Bevy_Sim2Sim/crates/`).  
**Related Spec:** [V3_ABI_SPEC.md](V3_ABI_SPEC.md) (see Section 6 for Outer Runtime API, Protocol Upgrades, and Section 6.7 RUA Loco-Manipulation WBC)

---

## 1. Context

Prior Sai Lab explorations evaluated teleoperation and imitation-learning Vision-Language-Action (VLA) models as an upper-layer embodied policy paradigm (including frozen `experiments/goose_v02_vla` scaffolding and historical Unitree G1 science-station recordings). As Sai Lab transitioned Goose V0.3R3 280 to the V3 `100 Hz` terrain-aware runtime, keeping an imitation-learning VLA in the mainline control loop created an architectural mismatch between semantic reasoning and high-rate physical contact control.

## 2. Decision

Sai Lab **no longer pursues teleoperation / imitation-learning VLA as a mainline direction**.

The mainline embodied architecture is cleanly split into a **Three-Layer First-Principles Control Hierarchy** (with the underlying `458-D -> 18-D` ONNX ABI strictly frozen):

1. **Layer 3 — Event-Triggered System 2 Brain (RUA, Streaming Generalist Foundation Model, Astra 6.3 / Skydive / Prefix-Cached Streaming Paradigm):**
   - Sleeps during nominal motion and wakes asynchronously on task events (`SUCCEEDED`, `SAFE_HOLD`, `ABORTED_SAFETY`, System 1.5 `OOD / Abstain`, or human replanning).
   - Emits high-level task goals: async Action goals (`send_goal` / `cancel_goal`), local waypoints/heading deltas (`dx_local`, `dy_local`, `dyaw_local`), posture/crouch targets (`target_com_height`), `upper_6dof` gaze/head/beak targets, and high-level **`BeakEEGoal`** end-effector manipulation targets for the **HOMIE + FALCON + HiWET RUA Loco-Manipulation WBC** (superseding monolithic end-to-end Pickup PPO, with `PickupGoalAdapter` retained strictly for backward compatibility).
2. **Layer 2 — System 1.5 Tactical Monitor & Safety Gate (`5–20 Hz`, Single-Forward Multimodal Model, `Clef-2` / `OpenJev-2` / `Laya VegaML` Paradigm):**
   - Runs a single deterministic forward pass (no autoregressive Chain-of-Thought) over synchronized camera frames + fixed-schema structured telemetry JSON (`export_system15_state()`, `goose-v3-sys15-v1`) and additive manipulation sideband feedback (`export_loco_manip_state()`, `goose-v3-loco-manip-v1`).
   - Drives skill routing via `SkillRegistry`, adjusts dynamic `derate_level` (`NORMAL`, `CAUTIOUS`, `CRAWL`, `HOLD`), issues immediate preemption via `cancel_and_hold(reason)` / `CancelGoal`, and triggers conformal `OOD / Abstain` handoff to System 2.
3. **Layer 1 — Deterministic Cerebellum & ROS 2 Control Shell (`50 Hz` policy / `100 Hz` implicit-PD physics):**
   - Goose V3 Perceptive PPO skills (`standup_v3.onnx`, `locomotion_v3.onnx`, optional `run_v3.onnx`, optional **`loco_manip_wbc_v3.onnx`**, legacy backward-compatible `pickup` slot, and reserved `jump` slot) wrapped cleanly behind `ros2_control` / `BehaviorTree.CPP` hardware guards and a ROS 2 Action-compatible async Goal state machine (`ActionGoal`).
   - Runs deterministically at **`50 Hz` policy cadence** (`V3_POLICY_DT = 0.020 s`) over **`100 Hz` implicit-PD physics** (`V3_PHYSICS_DT = 0.010 s`, `V3_SUBSTEPS = 2`, `V3_IMPLICIT_KD = True`) with **`17 x 11` local 2.5D ego-yaw height-scan** (`187-D` within `V3_OBS_DIM = 458`) and **auto-HoST StandUp**.
   - Directly owns terrain geometry reflexes, dynamic balance, foot-contact stabilization, blind exteroception dropout handling (`extero_valid == 0.0`), automatic fall detection & recovery, `cmd_lease_timeout_s` deadman-switch protection, and strict hardware safety invariants.

Direct operator / game-style **3C (`velocity_3c`)** control remains supported as a sibling upper-layer driver into the exact same V3 cerebellum ABI (`step_velocity`).

## 3. Rationale

- **Shrinking middle ground of imitation-learning VLA:** Imitation-learning VLA models sit in an unfavorable middle ground — too slow and brittle under unmodeled contacts, slippage, impacts, and fall recovery compared with RL/PPO cerebellums, yet narrower in open-world semantic generalization and long-horizon reasoning than streaming generalist foundation models (**RUA**).
- **Clean separation of timescales and failure domains:** Pushing all high-rate contact dynamics, terrain adaptation, and physical safety enforcement down into the `50 Hz` PPO cerebellum lets System 1.5 (`5–20 Hz`) and System 2 (event-triggered) operate cleanly on tactical safety gating, skill routing, and long-horizon reasoning without risking torque/ROM/impact instability.
- **First-principles architectural constraints:**
  1. **Native 3D/proprioceptive state over GUI pixel guessing:** System 1.5 receives exact distilled terrain scalars (`ahead_max_step_m`, `ahead_min_drop_m`, `slope_deg`, `extero_valid`) and safety margins alongside RGB instead of downsampled screenshot-only tokens.
  2. **Stateful streaming vs. stateless cold calls:** System 2 preserves persistent KV/prefix-cached context and only wakes on explicit goal/safety events, rather than re-sending bloated uncalibrated telemetry every tick.
  3. **Calibrated single-forward tactical gate vs. autoregressive CoT at `5–20 Hz`:** Hard latency bounds and conformal `OOD / Abstain` require deterministic single-forward decision heads (`CancelGoal`, `derate_level`, skill routing) paired with hard lease watchdogs (`cmd_lease_timeout_s = 0.5 s`).
- **Legacy imitation heads:** Legacy imitation-learning action heads may be retained solely as archived historical components, never as mainline development targets.

## 4. Runtime Contract (`RUA <-> V3 PPO Cerebellum`)

### 4.1 Upper-Layer RUA Inputs (`~5–15 Hz`)
RUA issues bounded command requests consumed by `CerebellumController` / `DualPolicyCerebellumRunner`:
- **Navigation / Waypoint (`step_rua_waypoint` / `step_waypoint`):**
  - Local body-frame displacement and heading error `(dx_local, dy_local, dyaw_local)` converted inside the cerebellum into bounded `(vx, vy, vyaw)` with arrival deadband (`stand` inside tolerance, `locomotion` outside).
- **Posture & Gaze / Manipulation (`v3_command`, `14-D` at `obs[256:270]`):**
  - `target_com_height` (`obs[259]`, nominal `0.326 m`, clamped to `[0.12, 0.36] m`) for crouch / overhang clearance.
  - `upper_6dof` (`obs[260:266]`): `(neck_yaw, neck_pitch, neck_mid_pitch, head_pitch, head_roll, beak)`.
  - `reserved_jump / target_torso_pitch_rad` (`obs[266]`, `cmd[10]`): `0.0` default for `standup`, `locomotion`, and `run`; carries **`target_torso_pitch_rad in [-0.10, +0.65]` rad** (`0.0` = upright, XZ mirror sign `+1.0`) for `loco_manip_wbc_v3` (see Section 6.7).
  - `mode_onehot` (`obs[267:270]`): one-hot over `V3_MODES = ("stand", "locomotion", "standup")`.

### 4.2 Lower-Layer V3 PPO Cerebellum Responsibilities (`50 Hz` policy / `100 Hz` physics)
- **Observation & Terrain Reflexes (`458-D`):** `4 x 64` oldest-first proprioception history (`256-D`) + `14-D` `v3_command` + `1-D` `extero_valid` + `187-D` (`17 x 11`) downward floor height-scan (`V3_TERRAIN_FLOOR_GROUP = 1`, ignoring `V3_TERRAIN_OVERHANG_GROUP = 4`, zeroed when `extero_valid == 0.0`).
- **Dual-Policy Routing (`DualPolicyCerebellumRunner`):** Routes `standup` -> `standup_v3.onnx` and `stand` / `locomotion` -> `locomotion_v3.onnx` over one continuous `4 x 64` proprioception buffer and slew-limited target stream.
- **Auto-HoST StandUp:** Sustained torso tilt (`up_z < 0.55` for `10` ticks) overrides upper-layer velocity/waypoint inputs (`eff_api_mode = "auto_standup"`, zeroed `(vx, vy, vyaw)`, nominal height) and drives `standup` recovery until `up_z >= 0.94` settles for `25` ticks.
- **Hardware & Safety Invariants (`V3SafetyConfig` & `V3UnifiedTargets`):**
  - Strict clamping within `[cmd_lo, cmd_hi]` and `[hard_lo, hard_hi]` (commands never exceed hardware limits).
  - Quiet-beak gate: `v3_command[beak] == 0.0` strictly forces `targets[5] = 0.0 rad`; active beak commands clamp within `[-0.65, 0.0] rad`.
  - Slew limit `max_target_delta_rad = 0.15 rad/tick` (during normal control), ROM tolerances (`post_stand_all18_rom_tol = 0.001 rad`, `kipup_passive_rom_tol = 0.025 rad`), sustained head/beak force guard (`< 5.0 N` over `50 ms` / `5` substeps post-rise), `max_positive_mech_power_w = 750.0 W`, thermal thresholds (`0.75` warn / `0.85` limit), and `self_penetration_tol_m = -1e-6 m`.

## 5. Compatibility & Frozen Archive Policy

- **Frozen Read-Only Archives (DO NOT MODIFY):**
  - `experiments/goose_v02_vla` and all `experiments/goose_v02_*` directories
  - `experiments/goose_v03_ppo/v2/` and `Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/`
  - `Bevy_Sim2Sim/artifacts/goose_v03r3_280_handoff_20261130/bundle/`
- **Historical Documentation:** Pre-pivot Unitree G1 / science-station VLA footage and notes in `README.md` and `Bevy_Sim2Sim/README.md` are preserved as historical records and do not represent active mainline targets.
- **V3 Code-Level Compatibility Aliases (`experiments/goose_v03_ppo/v3/abi.py`):**
  - Existing ABI symbols named `vla_*` remain supported **solely as backward-compatible identifiers for RUA closed-loop waypoint control** so existing Python tests, Rust bindings, and serialized telemetry remain 100% compatible:
    - `CerebellumController.step_waypoint(...)` sets `V3Telemetry.control_api_mode == "vla_waypoint"`.
    - `V3SafetyConfig.vla_waypoint_gains = (1.0, 1.0, 1.2)`, `vla_max_vel = (0.60, 0.35, 1.0)`, `vla_arrival_tol_m = 0.04`, `vla_yaw_tol_rad = 0.05`.
  - New runtime entrypoints in `experiments/goose_v03_ppo/v3/runtime/dual_runner.py` expose explicit **RUA** aliases (`step_rua_waypoint`, `step_world_rua_waypoint`, with `tel.extra["upper_layer"] == "RUA"`) delegating cleanly to the ABI.

## 6. Post-Training Outer Protocol & Runtime API Roadmap

Without modifying any frozen `458-D -> 18-D` ONNX policy weights or disturbing ongoing V3 PPO training, six outer runtime protocol upgrades are scheduled across `experiments/goose_v03_ppo/v3/runtime/` and `Bevy_Sim2Sim/crates/` once the active training wave completes (full normative definitions in [V3_ABI_SPEC.md Section 6](V3_ABI_SPEC.md#6-outer-runtime-protocol--api-upgrades-three-layer-rua--system-15--ros-2-action-interface)):

1. **`SkillRegistry` N-Skill Hot-Swap Registry:** Generalize Python `V3PolicyRegistry` / `DualPolicyCerebellumRunner` and Rust `GooseDualPolicyController` from hardcoded 2-slot routing to extensible multi-skill dispatch (`standup`, `locomotion`, `pickup`, reserved `jump`).
2. **`cancel_and_hold(reason)` & Dynamic `DerateLevel`:** First-class emergency hold entrypoint plus runtime velocity/slew/torque scaling (`NORMAL`, `CAUTIOUS`, `CRAWL`, `HOLD`) for System 1.5 preemption and OOD/Abstain.
3. **ROS 2 Action-Compatible Async `ActionGoal` Shell:** Stateful `send_goal` / `cancel_goal` / `get_feedback` wrapper emitting standard lifecycle states (`IDLE`, `ACTIVE`, `SUCCEEDED`, `CANCELED`, `PREEMPTED_BY_STANDUP`, `SAFE_HOLD`, `ABORTED_SAFETY`) and residual feedback.
4. **Fixed-Schema `export_system15_state()` JSON:** Compact deterministic key-order summary (`goose-v3-sys15-v1`) with task status, proprioceptive summary, 4-D distilled terrain scalars from the `17 x 11` scan, and hardware safety margins.
5. **Command Lease Watchdog & Time Alignment:** `cmd_lease_timeout_s` (`0.5 s` default) auto-transitioning into `SAFE_HOLD` on communication stalls, plus synchronized `(tick_seq, sim_time_s, wall_ts_ms)` timestamps.
6. **`PickupGoalAdapter` Runtime Wrapper (Legacy Compatibility):** High-level local object `(x, y, z, yaw)`, cargo kind, and grasp toggle mapped internally at `50 Hz` into `v3_command` + `PickupPhase` feedback for the legacy `"pickup"` slot.

### 6.7 HOMIE + FALCON + HiWET RUA Loco-Manipulation WBC (`loco_manip_wbc_v3`)

**Deprecation of Monolithic End-to-End Pickup PPO:** Sai Lab **deprecates monolithic end-to-end 3-box Pickup PPO (`pickup_v3.onnx`) as a mainline direction**. Coupling task-specific object grasping, upper-body trajectory sequencing, and bipedal balance inside one end-to-end PPO policy proved brittle under exploration noise and unable to generalize to open-world RUA manipulation. Existing `v3/pickup/` scaffolding, `PickupGoalAdapter`, and the canonical `"pickup"` registry slot remain intact strictly for backward compatibility.

The mainline manipulation cerebellum is a general-purpose **HOMIE + FALCON + HiWET Whole-Body Loco-Manipulation Controller (`v3/wbc/`, `loco_manip_wbc_v3.onnx`)** registered under optional skill slot `"loco_manip": ("wbc", "loco_manip_wbc_v3.onnx")` in `SkillRegistry` with **zero breaking change** to the frozen `458-D -> 18-D` ONNX ABI (`V3_ABI_VERSION = 3`) or `goose-v3-sys15-v1` (`23+4` keys):

1. **Zero-Break `obs[266]` (`cmd[10]`) Pitch Command:** `obs[266]` carries `target_torso_pitch_rad in [-0.10, +0.65]` rad (`0.0` = upright; already matches `V3_MIRROR_COMMAND_SIGNS[10] == +1.0`) when dispatching `loco_manip_wbc_v3`, while remaining strictly `0.0` by default for `"standup"`, `"locomotion"`, and `"run"` (and forcibly zeroed under `SAFE_HOLD` or `"standup"` preemption).
2. **Decoupled Deterministic Upper-6DOF PD/IK + 12-DOF Lower-Body PPO Balance (`V3LocoManipTargets`):**
   - **Upper 6-DOF (`targets[0:6]`):** Computed **100% deterministically** from `obs[260:266]` (ignoring raw RL actor outputs `raw[0:6]`) via `50 Hz` **HiWET** damped-least-squares Jacobian IK (`v3/wbc/ik.py`) + gravity feedforward (`supported_torque / kp`), with slew limiting (`upper_gain = 0.55`, `|delta| <= 0.14 rad/tick`), strict hardware/command clamps, and quiet-beak gating (`beak == 0.0` whenever `cmd[9] == 0.0`).
   - **Lower 12-DOF (`targets[6:18]`):** Perceptive PPO balance covering deep squat (`target_com_height in [0.145, 0.340]` m), active forward torso pitch (`[-0.10, +0.65]` rad), omnidirectional multi-terrain walking, **HOMIE** randomized upper-body pose curriculum, and **FALCON** 3D beak payload (`0..6 N` ~ `0..0.6 kg`) & external wrench (`±4 N`) domain randomization for robust payload compensation.
3. **KMP Stability & Floor-Clearance Clamp:** HiWET IK enforces safe beak floor clearance (`z >= floor_z + 0.008 m` unless pinching) and `com_support_margin_m` clamping inside the foot support polygon, reporting `reach_saturated` and `stability_clamped` instead of destabilizing the robot.
4. **RUA Downward Goal (`BeakEEGoal`) & Additive Upward Feedback (`export_loco_manip_state`):**
   - **Downward (`v3/runtime/protocol.py`):** `BeakEEGoal(target_pos_xyz, target_pitch_rad, target_yaw_rad, beak_aperture_rad, frame="world_stabilized"|"torso", grip_torque_limit_nm)` cleanly specifies open-world beak end-effector targets for System 2 / System 1.5.
   - **Upward (`v3/runtime/protocol.py` & `DualPolicyCerebellumRunner.export_loco_manip_state()`):** Additive sideband JSON (`schema_version = "goose-v3-loco-manip-v1"`, time-aligned via `tick_seq`, `sim_time_s`, `wall_ts_ms`) exposing `beak_ee_pos_local`, `beak_ee_err_m`, `reach_saturated`, `stability_clamped`, `com_support_margin_m`, `beak_aperture_rad`, `beak_pad_contact`, and `estimated_payload_kg`, leaving `goose-v3-sys15-v1` (`23+4` keys) 100% unchanged.
