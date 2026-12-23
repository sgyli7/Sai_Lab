# Sai_Labs Custom Jolt 5.6.0 Patches (`native/jolt_bridge/upstream/Jolt`)

All six patches are cleanly isolated behind preprocessor macro guards defined in
`upstream/Jolt/Core/Core.h` (all default to `1`). Compiling with `-DSAI_JOLT_PATCH_<NAME>=0`
disables any individual patch and restores 100% upstream Jolt 5.6.0 behavior.

## Patch Summary

| ID | Macro Guard (Default `1`) | Modified Files | Purpose |
| :--- | :--- | :--- | :--- |
| **P1** | `SAI_JOLT_PATCH_MOTOR_ARMATURE` | `Core/Core.h`, `Physics/Constraints/ConstraintPart/AngleConstraintPart.h`, `Physics/Constraints/HingeConstraint.{h,cpp}`, `Physics/PhysicsSystem.cpp` | Optional reflected rotor inertia `mMotorArmature` ($\text{kg}\cdot\text{m}^2$) along the 1-D hinge motor axis only |
| **P2** | `SAI_JOLT_PATCH_PAIR_MANIFOLD_PREVIEW` | `Core/Core.h`, `Physics/Collision/ContactListener.h`, `Physics/Constraints/ContactConstraintManager.{h,cpp}`, `Physics/PhysicsSystem.cpp` | Pair-wide manifold preview callback `OnBodyPairManifoldsCollected` before constraint construction (+ optional `OnContactSolved` exact post-solve impulse callback) |
| **P3** | `SAI_JOLT_PATCH_PER_CONTACT_SPRING` | `Core/Core.h`, `Physics/Collision/ContactListener.h`, `Physics/Constraints/ConstraintPart/ContactConstraintPart.h`, `Physics/Constraints/ContactConstraintManager.{h,cpp}` | Per-contact-point normal soft spring (`SpringSettings`, implicit Euler `k_i` / `c_i`) |
| **P4** | `SAI_JOLT_PATCH_PER_CONTACT_MAX_IMPULSE` | `Core/Core.h`, `Physics/Collision/ContactListener.h`, `Physics/Constraints/ConstraintPart/ContactConstraintPart.h`, `Physics/Constraints/ContactConstraintManager.{h,cpp}` | Per-contact-point non-penetration normal impulse upper cap $\lambda_n \in [0, \lambda_{n,\max}]$ |
| **P5** | `SAI_JOLT_PATCH_HEIGHTFIELD_NON_POT` | `Core/Core.h`, `Physics/Collision/Shape/HeightFieldShape.cpp` | Fix `HeightFieldShape::SetHeights` range-block hierarchy propagation for non-power-of-two block counts |
| **P6** | `SAI_JOLT_PATCH_UNWRAPPED_LIMITED_HINGE` | `Core/Core.h`, `Physics/Constraints/HingeConstraint.{h,cpp}` | Stateless midpoint-unwrapped angle, motor error, and limit distances for limited hinges with span $> \pi$ |

---

## Detailed Mathematical & Implementation Notes

### P1 — `mMotorArmature` + MuJoCo `implicit_kd` & `frictionloss` Block KKT
- **Settings/API**: Added `float mMotorArmature = 0.0f;`, `bool mMotorExplicitStiffness = false;`, and `float mMotorFrictionLoss = 0.0f;` to `HingeConstraintSettings` (serialized in `SaveBinaryState`/`RestoreBinaryState`) and matching getters/setters on `HingeConstraint`. All default to `0` / `false` (exact upstream Jolt behavior unless opted in).
- **Physics**: A geared actuator rotor with reflected inertia $A \ge 0$ ($\text{kg}\cdot\text{m}^2$) contributes kinetic energy $\frac{1}{2} A \dot{q}^2$ strictly along the 1-D hinge axis $\mathbf{a}$ without altering either body's 3-D rigid-body inertia tensor (leaving swing-leg and off-axis inertia completely untouched).
- **Exact Formulation**:
  - Rigid-body 1-D inverse effective inertia is $K_{\text{body}} = \mathbf{a}^T (I_1^{-1} + I_2^{-1}) \mathbf{a} = I_{\text{eff}}^{-1}$, and combined axis inverse effective inertia is $K_{\text{arm}} = K_{\text{body}} / (1 + K_{\text{body}} A)$.
  - **Standard `SpringPart` mode (`mMotorExplicitStiffness == false`)**: passes $K_{\text{arm}}$ into `SpringPart::CalculateSpringPropertiesWithSettings(...)` and solves clamped motor impulse $\Lambda_m \in [\Delta t \tau_{\min}, \Delta t \tau_{\max}]$, parallel dry Coulomb friction $\Lambda_f \in [-\Delta t f_{\text{loss}}, +\Delta t f_{\text{loss}}]$, and unclamped rotor reaction $\Lambda_a = -A(\dot{q}^+ - \dot{q}^-)$ via closed-form 1-D KKT elimination.
  - **Exact MuJoCo `implicit_kd` (`implicitfast`) mode (`mMotorExplicitStiffness == true`)**: eliminates Jolt `SpringPart`'s phantom $+\Delta t k_p$ overdamping while separating clamped electromagnetic spring torque from unclamped implicit viscous damping (`kd + passive_damping`, matching MuJoCo `model.dof_damping`):
    $$K_{\text{eff}} = \frac{K_{\text{body}}}{1 + K_{\text{body}}(A + \Delta t c)}, \qquad u_{\text{base}} = \frac{u_{\text{free}} + K_{\text{body}}(A \dot{q}^- - \Delta t c\,b)}{1 + K_{\text{body}}(A + \Delta t c)}$$
    $$\Lambda_s' = \text{Clamp}(-\Delta t k_p C,\; \Lambda_{\min},\; \Lambda_{\max}), \qquad \Lambda_f' = \text{Clamp}\!\left(-\frac{u_{\text{base}} + K_{\text{eff}} \Lambda_s'}{K_{\text{eff}}},\; -\Delta t f_{\text{loss}},\; +\Delta t f_{\text{loss}}\right)$$
    $$u' = u_{\text{base}} + K_{\text{eff}}(\Lambda_s' + \Lambda_f'), \qquad \Lambda_d' = -\Delta t c (u' + b), \qquad \Lambda_a' = -A(u' - \dot{q}^-)$$
  - Combined with the bridge-level per-substep piecewise-linear motor back-EMF speed-torque envelope (`SaiJoltArticulationHingeDesc::torque_speed_*`) and whole-robot positive mechanical power ceiling (`SaiJoltArticulationDesc::max_positive_mech_power_w = 750 W`), Jolt 5.6.0 matches MuJoCo 3.15.0's 18-joint step response to `0.0031 rad` (`0.18 deg`) and all 4 certified Goose V3 ONNX skills (`M1-B` 7/7 gates).
  - **Thread-safety & `JPH_ENABLE_ASSERTS`**: In `PhysicsSystem.cpp`, `step.mSetupVelocityConstraints` is created before `step.mApplyGravity`, depends on `step.mApplyGravity` completing (`num_apply_gravity_jobs + num_determine_active_constraints_jobs + 1`), and grants `BodyAccess::Grant(EAccess::Read, EAccess::Read)` in `JobSetupVelocityConstraints` so capturing `mInitialRelativeAngularVelocity` is 100% race-free, deterministic across worker thread counts, and assert-clean under `-DJPH_ENABLE_ASSERTS`.
  - When `mMotorArmature == 0.0f && !mMotorExplicitStiffness && mMotorFrictionLoss == 0.0f`, the code executes the exact upstream Jolt branch with zero overhead.

### P2 — Pair-Wide Manifold Preview (`OnBodyPairManifoldsCollected`) + Solved Impulse Callback (`OnContactSolved`)
- Added virtual guard `ContactListener::WantsBodyPairManifoldPreview()` (default `false`, zero overhead when unused) and callback `OnBodyPairManifoldsCollected(body1, body2, manifolds, num_manifolds, dt, io_overrides)`.
- Invoked across all three contact creation paths:
  1. `PhysicsSystem::ProcessBodyPair` (manifold reduction path),
  2. `PhysicsSystem::ProcessBodyPair` (non-reduction path),
  3. `ContactConstraintManager::TemplatedGetContactsFromCache` (cached body-pair reuse path).
- Bodies are always canonicalized (`body1.GetID() < body2.GetID()`) matching `OnContactAdded` / `OnContactPersisted`.
- Allows soil contact logic to inspect all contact manifolds/points of a body pair simultaneously (e.g., blade bottom + side edges + teeth, or full foot sole across multiple terrain triangles), filter out phantom thin-sheet internal triangle-edge contacts orthogonal to `Body::GetWorldSpaceSurfaceNormal`, and partition bearing area via smooth co-directional weights $A_i = A_{\text{total}} / \sum_j \max(0, \mathbf{n}_i \cdot \mathbf{n}_j)^2$ so mesh triangulation cannot multiply bearing capacity.
- Also added optional `WantsContactSolvedCallback()` / `OnContactSolved(body1, body2, ContactSolvedImpulse)` invoked in `ContactConstraintManager::StoreAppliedImpulses` so callers (Goose sole/head force sensors and Nested Multi-Rate kinematic proxies) receive exact solved normal, friction, and angular-friction impulses without pre-solve approximation.

### P3 — Per-Contact Soft Spring (`ContactPointOverride::mNormalSpringSettings`)
- Extended `ContactConstraintPart` with `float mSoftness` and `CalculateConstraintPropertiesWithSpring(...)`.
- For penetrating points ($d = (p_1 - p_2)\cdot\mathbf{n} > 0$), configures implicit Euler spring $F_n^+ = k_i d^+ - c_i v_n^+$ with $\gamma = \frac{1}{\Delta t(c_i + \Delta t k_i)}$, $b = -\Delta t k_i \gamma d$, and $m_{\text{eff}} = (K + \gamma)^{-1}$.
- For speculative separated points ($d \le 0$), preserves `speculative_contact_velocity_bias = -d / dt` with $C = 0$ so there is zero mid-air drag and continuous activation upon entry.
- Skips hard Baumgarte position projection (`sSolvePositionConstraint`) on points with an active soft spring, matching upstream Jolt's `AxisConstraintPart` / `AngleConstraintPart` convention.

### P4 — Per-Contact Normal Non-Penetration Impulse Cap (`mMaxNormalImpulse`)
- Extended `ContactConstraintManager::WorldContactPoint` with `float mMaxNormalImpulse = FLT_MAX`.
- In `sSolveVelocityConstraint`, clamps normal non-penetration impulse to `Clamp(total_lambda, 0.0f, wcp.mMaxNormalImpulse)` instead of `max(total_lambda, 0.0f)`.
- In `sWarmStartConstraint`, clamps warm-started normal impulse via `WarmStartClamped(..., wcp.mMaxNormalImpulse)` so warm-start never exceeds the current bearing budget.
- Because Coulomb friction bounds `max_linear_lambda` and `max_angular_lambda` sum `wcp.mNonPenetrationConstraint.GetTotalLambda()`, tangential friction automatically respects the capped normal force.
- In `sSolvePositionConstraint`, skips hard Baumgarte pushout when `wcp.mMaxNormalImpulse < FLT_MAX` so overloaded contacts yield and sink smoothly into soft soil rather than snapping back up.

### P5 — `HeightFieldShape::SetHeights` Non-Power-of-Two Hierarchy Fix
- In upstream Jolt 5.6.0, `HeightFieldShape`'s constructor and `DecodingContext::WalkHeightField` store range-block hierarchy level $L \in [0, \text{max\_level} - 1]$ at `sGridOffsets[L]` with row stride `min(1U << L, max_stride)` where `max_stride = (num_blocks + 1) >> 1`.
- Upstream `SetHeights` erroneously computed intermediate destination strides via `sGetRangeBlockOffsetAndStride(num_blocks >> 1, max_level - 1, ...)`, which produces wrong strides whenever `num_blocks` is not a power of two (e.g., `384x384` samples with `mBlockSize = 4` has `num_blocks = 96`, `max_stride = 48`; level 5 has stored stride `32`, whereas upstream wrote with stride `24`, corrupting unrelated bounds and leaving actual ancestors stale).
- Fixed `SetHeights` to compute `dst_level = cur_level - 2`, `dst_offset = sGridOffsets[dst_level]`, `dst_stride = min(1U << dst_level, max_stride)` and track exact valid cell counts `(level_blocks + 1) >> 1` at each level up to the root `mRangeBlocks[0]`.

### P6 — Stateless Midpoint-Unwrapped Limited Hinge (`SAI_JOLT_PATCH_UNWRAPPED_LIMITED_HINGE`)
- **Root Cause**: Upstream Jolt 5.6.0's `HingeConstraint` wraps every position-motor error and limit distance through `CenterAngleAroundZero(mTheta - target) ∈ [-π, +π]`. For any limited hinge whose ROM spans more than $\pi$ rad (e.g. Goose `left_hip_pitch` `[-1.20, +2.85]` rad, span `4.05 rad > π`, or `right_hip_pitch` `[-2.85, +1.20]` rad), commanding a target on the opposite side of the ROM when $|q - q_{\text{target}}| > \pi$ (e.g. folded at `+2.75 rad`, commanded `-1.00 rad` $\Rightarrow \Delta q = +3.75\text{ rad}$) wraps the motor error to `-2.533 rad` — inverting torque sign and pinning the hip hard against the `+2.85 rad` stop instead of unfolding through `0`. Likewise, any transient impact overshoot past $\pm\pi$ wraps into the opposite sign.
- **Stateless Unwrapping**: Added private helper `HingeConstraint::GetUnwrappedLimitedAngle(inWrappedTheta)`:
  $$\theta_{\text{mid}} = \tfrac{1}{2}(\theta_{\min} + \theta_{\max}), \qquad \theta_{\text{unwrapped}} = \theta_{\text{mid}} + \text{CenterAngleAroundZero}(\theta_{\text{wrapped}} - \theta_{\text{mid}})$$
  - Places the branch cut at $\theta_{\text{mid}} \pm \pi$, maximizing symmetric overshoot headroom ($\pi - \frac{\theta_{\max} - \theta_{\min}}{2} \approx 1.116\text{ rad}$ beyond both stops for Goose hips) with zero extra serialized state (deterministic across `SaveState`/`RestoreState`).
  - Applied in `GetCurrentAngle()` and `CalculateA1AndTheta()` whenever `mHasLimits == true`.
  - In `CalculateMotorConstraintProperties()` (both `SAI_JOLT_PATCH_MOTOR_ARMATURE` and upstream `#else` branches, for both `Position` and `PositionAndVelocity`), limited hinges compute linear unwrapped error $e = \theta - \text{Clamp}(\theta_{\text{target}}, \theta_{\min}, \theta_{\max})$ instead of `CenterAngleAroundZero(mTheta - mTargetAngle)`.
  - In `GetSmallestAngleToLimit()` and `IsMinLimitClosest()`, limited hinges compute `dist_to_min = mTheta - mLimitsMin` and `dist_to_max = mTheta - mLimitsMax` directly without `CenterAngleAroundZero`.
  - **Upstream Preservation**: Unconstrained hinges (`!mHasLimits`, e.g. continuous wheels and `beak_coupler_link`) execute the exact upstream wrapped path; `SetLimits` asserts (`[-π, 0]`, `[0, π]`) remain intact.
  - **Bridge Parity**: `sai_jolt_patch_flags()` exposes P6 on bit 6 (`1 << 6`, total `0x7F`), and `update_articulation_post_substep` computes unwrapped `q_now - prev_q` for limited hinges when deriving finite-difference `qvel`.
