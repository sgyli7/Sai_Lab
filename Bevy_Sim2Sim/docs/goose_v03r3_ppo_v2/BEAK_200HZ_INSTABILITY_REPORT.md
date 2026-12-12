# `beak_input_rotor` 200 Hz Explicit-`kd` Instability Report & Upstream Handoff (`[Goose V0.2]` / `V0.3R3`)

**Status:** `[blocked-plant]` for `pickup` (`mode="transport"`).  
**Scope:** Frozen base physics/drive in `sailab/light/{goose_v03r2_drive.py, drive.py, robot.xml}` (`PHYSICS_DT = 0.005 s` / `200 Hz`, `SUBSTEPS = 4`). No frozen files were modified; `CargoFastWorld` (`v2/pickup/`) parity is complete and ready once the plant fix lands.

---

## 1. Executive Summary

- Across all 18 actuated Goose joints, **17 of 18 joints** (`neck_yaw..head_roll` axes `0..4`, and all 12 leg joints axes `6..17`) are discrete-time stable at `200 Hz` under Python `Drive.apply()` (`kd * dt / M_ii <= 0.2280`, `max|eig| <= 0.9975`).
- **Only axis `5` (`beak_input_rotor`) is unstable in discrete time at `200 Hz`**: its diagonal inertia is `M_55 = 0.000408 kg*m^2` (`dof_armature = 0.0004 kg*m^2`), paired with explicit Python derivative gain `kd = 0.25 Nm*s/rad` (`kp = 20.0 Nm/rad`, `dof_damping = 0.001`, `frictionloss = 0.03 Nm`). This gives `kd * dt / M_55 = 3.0620`, placing the 5 ms closed-loop eigenvalue at **`max|eig| = 2.9399`** (`74.71x` amplitude growth per 20 ms policy step whenever motion exceeds the `0.03 Nm` stiction band).
- Why `walk` / `run` / `standup` are unaffected: they hold `targets[5] == 0.0` (`quiet-beak`), keeping `beak_input_rotor` locked inside `frictionloss = 0.03 Nm` at `q = 0.0`.
- Why `pickup` (`mode="transport"`) is blocked on frozen physics:
  1. At `beak = 0.0`, pad center spacing is **`0.00 mm`**, so opening/pinching/closing `beak_input_rotor` is strictly required by `PickupGrader`.
  2. With V2 ABI `UnifiedTargets(skill="pickup")` + PPO `STD_HARD_MIN = 0.05` (holding the other 17 joints fixed at `neutral`, no cargo), `EXACT_200HZ` violates the `0.001 rad` suite ROM limit by **`255x` (`max_rom = 0.25543 rad`, `max|qd| = 55.71 rad/s`)** — even at `std = 0.004`. Moving `kd = 0.25` to implicit MuJoCo `dof_damping` (`CF_IMPLICIT_KD`) eliminates the violation (**`max_rom = 0.00000 rad`**).
  3. Even with a noise-free deterministic slew-limited controller (`dq = +0.0018` or `+0.0025 rad/tick`), cargo tab contact breaks `0.03 Nm` stiction and triggers limit-cycle stop slamming across **`standard`, `blue`, and `red`** (`EXACT_200HZ`: `0/6` pass, `max_rom = 0.05897..0.15939 rad`). Under `CF_IMPLICIT_KD`, **`6/6` cases pass with `max_rom = 0.00000 rad`**.
  4. Raising armature alone (`CF_ARMATURE_0.002`, keeping `kd` explicit) stabilizes small moves (`max|eig| = 0.6137`) **but still fails fast return to the `0.0` hard stop** (`0.05500 rad` empty step overshoot; `0.05655 rad` under `UnifiedTargets` `std = 0.05`), making **implicit damping (`CF_IMPLICIT_KD`)** the cleanest, safest upstream fix.

---

## 2. Full 18-Joint `mj_fullM` 200 Hz Stability Table

Computed in `repro_beak_pole.py` via `mujoco.mj_fullM` at `spec.stand` (`dt = 0.005 s`, `SUBSTEPS = 4`) using the 2x2 semi-implicit Euler transition matrix with implicit `dof_damping` and explicit `Drive.apply()` `(kp, kd)`:

| Axis | Joint | `M_ii` (kg*m^2) | `kp` | `kd` | `kd*dt/M_ii` | `max\|eig\|` (5 ms) | `CF_IMPLICIT_KD` | `CF_ARMATURE_0.002` | Status |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| 0 | `neck_yaw` | 0.023019 | 25.0 | 0.40 | 0.0869 | 0.9545 | 0.9582 | 0.9565 | ok |
| 1 | `neck_pitch` | 0.111026 | 80.0 | 1.20 | 0.0540 | 0.9723 | 0.9737 | 0.9723 | ok |
| 2 | `neck_mid_pitch` | 0.060302 | 80.0 | 1.20 | 0.0995 | 0.9484 | 0.9531 | 0.9484 | ok |
| 3 | `head_pitch` | 0.014459 | 20.0 | 0.25 | 0.0865 | 0.9541 | 0.9579 | 0.9588 | ok |
| 4 | `head_roll` | 0.000824 | 2.0 | 0.03 | 0.1517 | 0.8943 | 0.9082 | 0.9689 | ok |
| **5** | **`beak_input_rotor`** | **0.000408** | **20.0** | **0.25** | **3.0620** | **2.9399** | **0.4954** | **0.6137** | **UNSTABLE** |
| 6 | `right_hip_yaw` | 0.049311 | 25.0 | 0.04 | 0.0041 | 0.9975 | 0.9975 | 0.9976 | ok |
| 7 | `right_hip_roll` | 0.127254 | 120.0 | 0.20 | 0.0079 | 0.9957 | 0.9957 | 0.9957 | ok |
| 8 | `right_hip_pitch` | 0.167903 | 120.0 | 0.20 | 0.0060 | 0.9967 | 0.9967 | 0.9967 | ok |
| 9 | `right_knee_pitch` | 0.080716 | 120.0 | 0.20 | 0.0124 | 0.9932 | 0.9933 | 0.9932 | ok |
| 10 | `right_ankle_pitch` | 0.029510 | 100.0 | 0.15 | 0.0254 | 0.9855 | 0.9859 | 0.9855 | ok |
| 11 | `right_ankle_roll` | 0.002193 | 60.0 | 0.10 | 0.2280 | 0.8640 | 0.8901 | 0.8869 | ok |
| 12 | `left_hip_yaw` | 0.049405 | 25.0 | 0.04 | 0.0040 | 0.9975 | 0.9975 | 0.9976 | ok |
| 13 | `left_hip_roll` | 0.127554 | 120.0 | 0.20 | 0.0078 | 0.9957 | 0.9957 | 0.9957 | ok |
| 14 | `left_hip_pitch` | 0.168214 | 120.0 | 0.20 | 0.0059 | 0.9967 | 0.9967 | 0.9967 | ok |
| 15 | `left_knee_pitch` | 0.080818 | 120.0 | 0.20 | 0.0124 | 0.9932 | 0.9933 | 0.9932 | ok |
| 16 | `left_ankle_pitch` | 0.029509 | 100.0 | 0.15 | 0.0254 | 0.9855 | 0.9859 | 0.9855 | ok |
| 17 | `left_ankle_roll` | 0.002194 | 60.0 | 0.10 | 0.2279 | 0.8640 | 0.8901 | 0.8869 | ok |

Axis 5 specifics: `armature = 0.0004`, `dof_damping = 0.001`, `frictionloss = 0.03 Nm`, `hard_range = [-1.498259, 0.0] rad`, `gain_20ms_4substeps = 74.71x`.

---

## 3. CPU Counterfactual Verification (`EXACT_200HZ` vs `CF_IMPLICIT_KD` & `CF_ARMATURE_0.002`)

### 3.1 Empty-Beak Stiction Threshold (`beak_pole_audit.json`)
In calm empty air at standing `neutral`:
- `delta = -0.00270 rad` (`kp * delta = -0.054 Nm`) moves substep 0 only and lands at `+0.030 Nm == frictionloss` on substep 1 (`end_qb = -0.3676`, `max|qd| = 0.40 rad/s`, `max_rom_excess = 0.00000`).
- `delta = -0.00275 rad` (`+0.033 Nm > 0.030 Nm` rebound on substep 1) breaks stiction and explodes (`max|qd| = 21.89 rad/s`, `max_rom_excess = 0.06282 rad`).
- `delta = -0.00400 rad` slams to `-1.4984 rad` (`max_rom_excess = 0.06149 rad`).
- `CF_IMPLICIT_KD` with a full **`-0.65 <-> 0.0` step**: `end_qb = -0.00053`, `max_rom_excess = 6.90e-06 rad` (well below `0.001`).
- `CF_ARMATURE_0.002` with a full **`-0.65 <-> 0.0` step**: stops oscillating internally but overshoots the `0.0` hard stop by `max_rom_excess = 0.05500 rad` (`end_qb = -0.00053`).

### 3.2 V2 ABI `UnifiedTargets(skill="pickup")` + PPO Beak Noise (`150` ticks, legs/neck held fixed at `neutral`)

| Config | PPO `beak` `std` | `max_rom_excess` (rad) | `max\|qd\|` (rad/s) | `end_qb` (rad) | Passes `<= 0.001` ROM Gate? |
|:---|---:|---:|---:|---:|:---:|
| `EXACT_200HZ` | 0.050 | **0.25543** | 55.71 | +0.0527 | **False** |
| `EXACT_200HZ` | 0.004 | **0.25543** | 55.71 | +0.0549 | **False** |
| **`CF_IMPLICIT_KD`** | **0.050** | **0.00000** | **13.84** | **-0.0039** | **True** |
| `CF_ARMATURE_0.002` | 0.050 | 0.05655 | 11.95 | -0.0044 | False (0.0 stop overshoot) |

### 3.3 Clean Pinch Counterfactuals Across `standard`, `blue`, `red`
Even with deterministic slew-limited closing (`tgt[5] = clip(q_beak + dq, cmd_lo, 0.0)` with zero noise):

| Config | Kind | `dq_close` (rad/tick) | `dual` ticks | Peak Pad Force (N) | `max_rom_excess` (rad) | End Cargo `z` (m) | Passes `<= 0.001` Gate? |
|:---|:---|---:|---:|---:|---:|---:|:---:|
| `EXACT_200HZ` | `standard` | +0.0018 | 0/180 | (17.4, 1.4) | **0.06329** | 0.009 | **False** |
| `EXACT_200HZ` | `standard` | +0.0025 | 1/180 | (8.5, 10.3) | **0.08068** | 0.016 | **False** |
| `EXACT_200HZ` | `blue` | +0.0018 | 5/120 | (3.3, 2.9) | **0.13680** | 0.006 | **False** |
| `EXACT_200HZ` | `blue` | +0.0025 | 3/120 | (3.3, 2.9) | **0.08767** | 0.006 | **False** |
| `EXACT_200HZ` | `red` | +0.0018 | 7/120 | (33.6, 30.9) | **0.05897** | 0.006 | **False** |
| `EXACT_200HZ` | `red` | +0.0025 | 8/120 | (33.7, 31.0) | **0.15939** | 0.006 | **False** |
| **`CF_IMPLICIT_KD`** | `standard` | +0.0025 | 80/180 | (5.2, 6.6) | **0.00000** | 0.009 | **True** |
| **`CF_IMPLICIT_KD`** | `standard` | +0.0200 | **177/180** | (29.2, 34.1) | **0.00000** | **0.602** | **True** |
| **`CF_IMPLICIT_KD`** | `blue` | +0.0025 | **86/120** | (11.5, 12.3) | **0.00000** | 0.025 | **True** |
| **`CF_IMPLICIT_KD`** | `blue` | +0.0200 | 10/120 | (12.4, 9.2) | **0.00000** | 0.006 | **True** |
| **`CF_IMPLICIT_KD`** | `red` | +0.0025 | **120/120** | (54.1, 50.0) | **0.00000** | **0.606** | **True** |
| **`CF_IMPLICIT_KD`** | `red` | +0.0200 | **116/120** | (51.4, 47.0) | **0.00000** | **0.607** | **True** |
| `CF_ARMATURE_0.002` | `standard` | +0.0200 | 174/180 | (23.5, 30.9) | 0.00000 | 0.604 | True |
| `CF_ARMATURE_0.002` | `blue` | +0.0200 | 36/120 | (11.7, 14.7) | 0.00000 | 0.006 | True |
| `CF_ARMATURE_0.002` | `red` | +0.0025 | 120/120 | (38.7, 33.6) | 0.00000 | 0.606 | True |

---

## 4. Concrete Upstream Proposal for `[Goose V0.2]` / `V0.3R3.1`

1. **Primary Recommendation — Move `beak_input_rotor` `kd` into Implicit `dof_damping` (`CF_IMPLICIT_KD`)**:
   - In the Goose plant/bundle (`robot.xml` + `sailab/*/drive.py` / `goose_v03r2_drive.py` + `contract.json`), move axis-5 derivative damping `kd = 0.25 Nm*s/rad` from the explicit 200 Hz software PD loop into MuJoCo's implicit joint damping (`dof_damping += 0.25`, `drive.kd[5] = 0.0`, or native hardware/Rust Bevy implicit damper at the rotor).
   - **Effect:** Exact `max|eig|` drops from `2.9399 -> 0.4954`, `UnifiedTargets(skill="pickup") + STD_HARD_MIN=0.05` runs at **`0.00000 rad` ROM excess**, step `-0.65 <-> 0.0` overshoot is `6.90e-06 rad`, and `6/6` cargo pinch counterfactuals pass cleanly (`standard` lifted `0.602 m`, `red` lifted `0.606 m`).
   - Also guarantees `0.0` physics change for `walk`/`run`/`standup` when `beak` is held at `0.0`.
2. **Alternative — Faster Sub-stepping for `beak_input_rotor`**:
   - Keep `kd = 0.25` explicit only if `Drive.apply()` + actuator step runs at `>= 1000 Hz` (`dt <= 0.001 s`, giving `kd*dt/M_55 <= 0.612`, `max|eig| < 1`), or return axis `5` to the `50 Hz` constant-torque/implicit-damping mouth drive used in `experiments/goose_v02_vla/source_mouth_rig.py`.
3. **Why Increasing `dof_armature` Alone Is Not Enough**:
   - Even at `armature = 0.002` (`5x` current), explicit `kd = 0.25` still produces `0.05500 rad` empty stop overshoot and `0.05655 rad` PPO stop overshoot against `0.0` (`55x` above `suite.py`'s `0.001 rad` hard fault threshold).

---

## 5. Reproducibility & Preserved GPU Pickup Readiness

- **Reproduce this audit on CPU (~4s):**
  ```bash
  WT="$(pwd)"
  PYTHONPATH="$WT:/home/ethan/.local/share/sai_lab/runtime_overlays/goose_source007_plane315_001:/home/ethan/ProjectBackups/2026-10-07/Sai_Lab/goose_native_discrete_admission_001/upstream315" \
    /home/ethan/models/unitree_g1/envs/arena_spark_cu13/bin/python \
    experiments/goose_v03_ppo/v2/pickup/repro_beak_pole.py \
    --json-out /home/ethan/Projects/Sai_Lab/Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_v2_20261211/pickup/beak_pole_audit.json
  ```
- **Preserved GPU Pickup World (`experiments/goose_v03_ppo/v2/pickup/`):**
  - `sensors.py`, `gpu_world.py`, `test_gpu_world.py` (`CargoFastWorld` + `CargoSensors`) remain verified at `3/3` parity/sensor/snapshot tests (`< 1e-5` 1-step & 4-substep `qpos` parity, `0.0` `batchdrive` torque parity, `overflow = 0`, `3072` envs @ `86,089 policy_sps` on GB10) and are ready to launch `PickupTask` PPO training immediately upon either upstream plant fix or explicit authorization for provisional `CF_IMPLICIT_KD` pre-training.
