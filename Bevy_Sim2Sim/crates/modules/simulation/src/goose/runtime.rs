//! Live Bevy/Rapier 100 Hz runtime coupling [`GooseRapierWorld`] with [`GooseDualPolicyController`]
//! and V3 outer runtime protocol upgrades (`V3_ABI_SPEC.md` §6).

use std::path::Path;

use rapier3d::dynamics::{JointAxis, MotorModel};
use rapier3d::math::Vector;
use robot_minigame::basis::{engine_to_source_vector, source_to_engine_vector};
use robot_minigame::goose::{
    ActionGoalFeedback, ActionGoalRequest, DerateLevel, GooseBundle, GooseDualPolicyController,
    GooseMode, GooseSensorInput, GooseV3Actor, GooseV3PolicyRegistry, PickupCommandOutput,
    PickupGoal, PickupStateInput, System15State, V3_FOOT_CONTACT_FORCE_THRESHOLD_N,
    V3_HEIGHT_SCAN_DIM, V3_HEIGHT_SCAN_NY, V3_IMPLICIT_KD, V3_NUM_JOINTS, V3_OBS_DIM,
    V3SafetyConfig, V3System15Sensors, V3Telemetry, proj_gravity_from_source_quat_wxyz,
};

use crate::goose::assembly::{
    GooseRapierWorld, GooseWorldConfig, SimulationError, TerrainHitSummary,
};

/// Canonical Goose V0.3R3 280 head/beak rigid-body names monitored for impact force (`hb_force_n`).
pub const GOOSE_HEAD_BEAK_BODY_NAMES: [&str; 5] = [
    "head_pitch",
    "head_roll",
    "beak_hinge",
    "beak_coupler_link",
    "beak_input_rotor",
];

/// Single 50 Hz policy + 100 Hz (2-substep) Rapier physics transition snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct GooseV3StepResult {
    /// Safety-checked 18-D absolute target radians applied to the Rapier implicit-kd motors.
    pub targets: [f32; V3_NUM_JOINTS],
    /// Controller telemetry emitted for this 50 Hz policy tick.
    pub telemetry: V3Telemetry,
    /// Full 458-D V3 observation fed to the routed actor (4x64 + 14 + 1 + 187).
    pub observation: [f32; V3_OBS_DIM],
    /// Torso world coordinates `(x, y, z)` in MuJoCo Z-up convention after physics step (m).
    pub root_position_source_m: [f32; 3],
    /// Total normal foot contact forces `[left_n, right_n]` (N).
    pub foot_contact_forces_n: [f32; 2],
    /// Sole altitude / contact penetration summary.
    pub terrain_summary: TerrainHitSummary,
}

/// Integrated 100 Hz implicit-kd Bevy/Rapier runtime for Goose V3 N-skill control
/// (3C body velocity, RUA closed-loop waypoint, ROS 2 Action goals, System 1.5 JSON,
/// command lease watchdog, dynamic derating, and `PickupGoalAdapter`).
pub struct GooseV3Runtime {
    /// Live 100 Hz Rapier multibody world (`MotorModel::ForceBased`).
    pub world: GooseRapierWorld,
    /// Stateful 50 Hz N-skill cerebellum controller (`standup`, `locomotion`, `pickup`, `jump` / neutral hold).
    pub controller: GooseDualPolicyController,
}

impl GooseV3Runtime {
    /// Wraps an already-constructed Rapier world and cerebellum controller.
    #[must_use]
    pub fn from_world_and_controller(
        world: GooseRapierWorld,
        controller: GooseDualPolicyController,
    ) -> Self {
        Self { world, controller }
    }

    /// Builds a 100 Hz Rapier world from `bundle` with a neutral-hold controller
    /// (actors may be attached or hot-swapped afterwards via [`Self::hot_swap_skill`] /
    /// [`Self::hot_swap_standup`] / [`Self::hot_swap_locomotion`]).
    pub fn from_bundle_neutral(
        bundle: &GooseBundle,
        world_config: GooseWorldConfig,
        safety: V3SafetyConfig,
        auto_standup_enabled: bool,
    ) -> Result<Self, SimulationError> {
        let world = GooseRapierWorld::from_bundle(bundle, world_config)?;
        let controller = GooseDualPolicyController::new(safety, auto_standup_enabled)?;
        Ok(Self { world, controller })
    }

    /// Builds a 100 Hz Rapier world and loads all discovered V3 ONNX actors from `registry`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bundle_and_registry(
        bundle: &GooseBundle,
        world_config: GooseWorldConfig,
        registry: &GooseV3PolicyRegistry,
        ort_library: Option<&Path>,
        safety: V3SafetyConfig,
        auto_standup_enabled: bool,
        verify_receipt: bool,
        verify_quiet_beak: bool,
    ) -> Result<Self, SimulationError> {
        let world = GooseRapierWorld::from_bundle(bundle, world_config)?;
        let controller = GooseDualPolicyController::from_registry(
            registry,
            ort_library,
            safety,
            auto_standup_enabled,
            verify_receipt,
            verify_quiet_beak,
        )?;
        Ok(Self { world, controller })
    }

    /// Returns whether the active Rapier world matches the V3 100 Hz implicit-kd timing contract.
    #[must_use]
    pub fn uses_100hz_implicit_kd(&self) -> bool {
        V3_IMPLICIT_KD && (self.world.config.dt_s - 0.010_f32).abs() < 1.0e-6
    }

    /// Registers a named skill actor into the controller's N-skill [`robot_minigame::goose::SkillRegistry`].
    pub fn register_skill(&mut self, skill_name: impl Into<String>, actor: Box<dyn GooseV3Actor>) {
        self.controller.register_skill(skill_name, actor);
    }

    /// Hot-swaps any skill slot live (`Some(actor)` mounts/replaces, `None` unmounts cleanly)
    /// without resetting proprioception history or physics state.
    pub fn hot_swap_skill(
        &mut self,
        skill_name: impl Into<String>,
        actor: Option<Box<dyn GooseV3Actor>>,
    ) {
        self.controller.hot_swap_skill(skill_name, actor);
    }

    /// Returns whether `skill_name` currently has a mounted actor.
    #[must_use]
    pub fn has_skill(&self, skill_name: &str) -> bool {
        self.controller.has_skill(skill_name)
    }

    /// Lists currently mounted skill names in deterministic sorted order.
    #[must_use]
    pub fn registered_skills(&self) -> Vec<&str> {
        self.controller.registered_skills()
    }

    /// Hot-swaps the StandUp actor live without resetting proprioception history or physics state.
    pub fn hot_swap_standup(&mut self, actor: Option<Box<dyn GooseV3Actor>>) {
        self.controller.hot_swap_standup(actor);
    }

    /// Hot-swaps the Locomotion actor live without resetting proprioception history or physics state.
    pub fn hot_swap_locomotion(&mut self, actor: Option<Box<dyn GooseV3Actor>>) {
        self.controller.hot_swap_locomotion(actor);
    }

    /// Latches autonomous StandUp recovery on the underlying controller.
    pub fn trigger_standup(&mut self) {
        self.controller.trigger_standup();
    }

    /// Resets controller proprioception history and fall-recovery state (keeps loaded actors).
    pub fn reset_controller(&mut self) {
        self.controller.reset();
    }

    /// Returns the active dynamic [`DerateLevel`].
    #[must_use]
    pub fn derate_level(&self) -> DerateLevel {
        self.controller.derate_level()
    }

    /// Updates the dynamic [`DerateLevel`] (velocity clamps, slew clamp, and optional torque scaling).
    pub fn set_derate_level(&mut self, level: DerateLevel) {
        self.controller.set_derate_level(level);
    }

    /// Enables or disables optional per-joint actuator torque scaling from [`DerateLevel`].
    pub fn set_torque_derate_enabled(&mut self, enabled: bool) {
        self.controller.set_torque_derate_enabled(enabled);
    }

    /// First-class emergency preemption entrypoint transitioning safely into `SAFE_HOLD`.
    pub fn cancel_and_hold(&mut self, reason: &str) -> ActionGoalFeedback {
        self.controller.cancel_and_hold(reason)
    }

    /// Clears `SAFE_HOLD`, restores `DerateLevel::Normal`, and refreshes the command lease.
    pub fn clear_hold(&mut self) {
        self.controller.clear_hold();
    }

    /// Updates the command lease watchdog timeout (s).
    pub fn set_cmd_lease_timeout_s(&mut self, timeout_s: f64) {
        self.controller.set_cmd_lease_timeout_s(timeout_s);
    }

    /// Stamps a fresh upper-layer command lease heartbeat.
    pub fn refresh_cmd_lease(&mut self) {
        self.controller.refresh_cmd_lease();
    }

    /// Returns remaining command lease duration in seconds (`>= 0.0`).
    #[must_use]
    pub fn lease_remaining_s(&self) -> f64 {
        self.controller.lease_remaining_s()
    }

    /// Submits an asynchronous ROS 2 Action-compatible goal (`V3_ABI_SPEC.md` §6.3).
    pub fn send_goal(
        &mut self,
        request: ActionGoalRequest,
    ) -> Result<ActionGoalFeedback, SimulationError> {
        Ok(self.controller.send_goal(request)?)
    }

    /// Cancels the active goal (matching `goal_id` if provided).
    pub fn cancel_goal(&mut self, goal_id: Option<&str>) -> ActionGoalFeedback {
        self.controller.cancel_goal(goal_id)
    }

    /// Returns the current ROS 2 Action-compatible [`ActionGoalFeedback`] snapshot.
    #[must_use]
    pub fn get_feedback(&self) -> ActionGoalFeedback {
        self.controller.get_feedback()
    }

    /// Exports the fixed-schema System 1.5 state summary (`goose-v3-sys15-v1`).
    #[must_use]
    pub fn export_system15_state(&self) -> System15State {
        self.controller.export_system15_state()
    }

    /// Exports [`Self::export_system15_state`] as deterministic 23-key + 4-key JSON.
    pub fn export_system15_state_json(&self) -> Result<String, serde_json::Error> {
        self.controller.export_system15_state_json()
    }

    /// Applies an external torso torque in MuJoCo Z-up coordinates `(tx, ty, tz)` (N*m).
    pub fn apply_torso_torque_source_nm(&mut self, torque_source_nm: [f32; 3]) {
        let torque_engine = source_to_engine_vector(torque_source_nm);
        self.world.world.bodies[self.world.torso_body].add_torque(
            Vector::new(torque_engine[0], torque_engine[1], torque_engine[2]),
            true,
        );
    }

    /// Reads the live Rapier state into a [`GooseSensorInput`] snapshot.
    #[must_use]
    pub fn collect_sensor_input(&self) -> GooseSensorInput {
        let quat_wxyz = self.world.root_quat_wxyz();
        let proj_grav = proj_gravity_from_source_quat_wxyz(quat_wxyz);
        let root = &self.world.world.bodies[self.world.torso_body];
        let ang_local_r = root.rotation().inverse() * root.angvel();
        let ang_vel_body = engine_to_source_vector([ang_local_r.x, ang_local_r.y, ang_local_r.z]);
        let qpos = self.world.joint_positions();
        let qvel = self.world.joint_velocities();
        let forces = self.world.foot_contact_forces_n();
        let foot_contact = [
            if forces[0] > V3_FOOT_CONTACT_FORCE_THRESHOLD_N {
                1.0
            } else {
                0.0
            },
            if forces[1] > V3_FOOT_CONTACT_FORCE_THRESHOLD_N {
                1.0
            } else {
                0.0
            },
        ];
        GooseSensorInput {
            proj_grav,
            ang_vel_body,
            qpos,
            qvel,
            foot_contact,
            up_z: -proj_grav[2],
        }
    }

    /// Reads live Rapier physical/safety measurements for [`System15State`] export.
    ///
    /// Computes mass-weighted whole-body CoM altitude above the local support floor (`com_height_m`,
    /// matching MuJoCo `subtree_com[torso_id, 2] - floor_z` at `~0.326 m` in stand_neutral),
    /// body-frame linear/yaw velocity (`vel_body_mps`), live head/beak contact force (`hb_force_n`),
    /// and positive joint mechanical power (`positive_power_w`).
    ///
    /// Phase-1 Rapier stubs: `max_thermal` is reported as `0.0` (no thermal integrator in Rapier
    /// world yet) and `self_pen_ok` is reported as `true` (all robot links share
    /// `GOOSE_ROBOT_COLLISION_GROUP` with self-collision disabled).
    #[must_use]
    pub fn collect_system15_sensors(
        &self,
        clean_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>,
    ) -> V3System15Sensors {
        let root = &self.world.world.bodies[self.world.torso_body];
        let inv_rot = root.rotation().inverse();
        let lin_local_r = inv_rot * root.linvel();
        let lin_body = engine_to_source_vector([lin_local_r.x, lin_local_r.y, lin_local_r.z]);
        let ang_local_r = inv_rot * root.angvel();
        let ang_body = engine_to_source_vector([ang_local_r.x, ang_local_r.y, ang_local_r.z]);

        let root_z = self.world.root_position_source_m()[2];

        // Mass-weighted whole-body CoM altitude (Rapier Y-up == MuJoCo source Z-up).
        let mut total_mass = 0.0_f64;
        let mut weighted_y = 0.0_f64;
        for &handle in self.world.body_handles.values() {
            if let Some(rb) = self.world.world.bodies.get(handle) {
                let m = f64::from(rb.mass());
                if m > 0.0 && m.is_finite() {
                    let cy = f64::from(rb.center_of_mass().y);
                    if cy.is_finite() {
                        total_mass += m;
                        weighted_y += m * cy;
                    }
                }
            }
        }
        let com_z_m = if total_mass > 1.0e-6 {
            (weighted_y / total_mass) as f32
        } else {
            root_z
        };

        // Local floor altitude from clean 17x11 scan (3x3 center -> 5x5 fallback -> sole altitude).
        let scan_patch_rel = |scan: &[f32; V3_HEIGHT_SCAN_DIM],
                              ix_r: std::ops::Range<usize>,
                              iy_r: std::ops::Range<usize>|
         -> Option<f32> {
            let mut sum = 0.0_f64;
            let mut count = 0_usize;
            for ix in ix_r {
                for iy in iy_r.clone() {
                    let v = scan[ix * V3_HEIGHT_SCAN_NY + iy];
                    if v.is_finite() && v > -0.95 {
                        sum += f64::from(v);
                        count += 1;
                    }
                }
            }
            if count > 0 {
                Some((sum / count as f64) as f32)
            } else {
                None
            }
        };
        let floor_z_m = clean_scan
            .and_then(|scan| {
                scan_patch_rel(scan, 3..6, 4..7)
                    .or_else(|| scan_patch_rel(scan, 2..7, 3..8))
                    .map(|rel| root_z + rel)
            })
            .unwrap_or_else(|| {
                let sole_y = self.world.terrain_hit_summary().min_sole_y_m;
                if sole_y.is_finite() { sole_y } else { 0.0 }
            });
        let com_height_m = (com_z_m - floor_z_m).max(0.0);

        // Live head/beak contact force magnitude (N) across Rapier active contact manifolds.
        let dt = self.world.world.integration_parameters.dt.max(1.0e-6);
        let mut hb_force_n = 0.0_f32;
        for pair in self.world.world.contact_pairs() {
            if !pair.has_any_active_contact() {
                continue;
            }
            let touches_hb = [pair.collider1, pair.collider2].into_iter().any(|col| {
                self.world
                    .world
                    .colliders
                    .get(col)
                    .and_then(|c| c.parent())
                    .is_some_and(|parent| {
                        GOOSE_HEAD_BEAK_BODY_NAMES
                            .iter()
                            .any(|name| self.world.body_handles.get(*name) == Some(&parent))
                    })
            });
            if touches_hb {
                let f = pair.total_impulse_magnitude() / dt;
                if f.is_finite() {
                    hb_force_n += f;
                }
            }
        }

        // Instantaneous positive mechanical joint power estimate (W) bounded by per-joint torque limits.
        let qpos = self.world.joint_positions();
        let qvel = self.world.joint_velocities();
        let targets = self.controller.last_targets();
        let torque_scale = self.controller.effective_torque_scale();
        let mut positive_power_w = 0.0_f32;
        for m in &self.world.joints {
            let i = m.index;
            let max_t = m.max_torque * torque_scale;
            let tau = (m.kp * (targets[i] - qpos[i]) - m.kd * qvel[i]).clamp(-max_t, max_t);
            let p = tau * qvel[i];
            if p.is_finite() && p > 0.0 {
                positive_power_w += p;
            }
        }

        V3System15Sensors {
            com_height_m,
            vel_body_mps: [lin_body[0], lin_body[1], ang_body[2]],
            hb_force_n,
            // Phase-1 Rapier stubs (documented above): no thermal integrator or self-collision yet.
            max_thermal: 0.0,
            positive_power_w,
            self_pen_ok: true,
            sim_time_s_override: None,
            wall_ts_ms_override: None,
        }
    }

    fn sync_system15_sensors(&mut self, clean_scan: Option<&[f32; V3_HEIGHT_SCAN_DIM]>) {
        let extra = self.collect_system15_sensors(clean_scan);
        self.controller.update_system15_sensors(extra);
    }

    /// Executes one 50 Hz 3C velocity policy step followed by two 100 Hz implicit-kd Rapier steps.
    #[allow(clippy::too_many_arguments)]
    pub fn step_velocity(
        &mut self,
        extero_valid: f32,
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
        mode_override: Option<GooseMode>,
    ) -> Result<GooseV3StepResult, SimulationError> {
        let sensors = self.collect_sensor_input();
        let scan = self.world.query_height_scan_17x11(extero_valid);
        self.sync_system15_sensors((extero_valid > 0.5).then_some(&scan));
        let (targets, telemetry, observation) = self.controller.step_velocity(
            &sensors,
            extero_valid,
            Some(&scan),
            vx,
            vy,
            vyaw,
            target_com_height,
            upper_6dof,
            reserved_jump,
            mode_override,
        )?;
        self.apply_targets_and_step(targets, telemetry, observation)
    }

    /// Executes one 50 Hz step routed to a named skill in the N-skill registry.
    #[allow(clippy::too_many_arguments)]
    pub fn step_skill(
        &mut self,
        skill_name: &str,
        extero_valid: f32,
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
        mode_override: Option<GooseMode>,
    ) -> Result<GooseV3StepResult, SimulationError> {
        let sensors = self.collect_sensor_input();
        let scan = self.world.query_height_scan_17x11(extero_valid);
        self.sync_system15_sensors((extero_valid > 0.5).then_some(&scan));
        let (targets, telemetry, observation) = self.controller.step_skill(
            skill_name,
            &sensors,
            extero_valid,
            Some(&scan),
            vx,
            vy,
            vyaw,
            target_com_height,
            upper_6dof,
            reserved_jump,
            mode_override,
        )?;
        self.apply_targets_and_step(targets, telemetry, observation)
    }

    /// Executes one 50 Hz RUA local waypoint/yaw step followed by two 100 Hz Rapier physics steps.
    #[allow(clippy::too_many_arguments)]
    pub fn step_rua_waypoint(
        &mut self,
        extero_valid: f32,
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
    ) -> Result<GooseV3StepResult, SimulationError> {
        let sensors = self.collect_sensor_input();
        let scan = self.world.query_height_scan_17x11(extero_valid);
        self.sync_system15_sensors((extero_valid > 0.5).then_some(&scan));
        let (targets, telemetry, observation) = self.controller.step_rua_waypoint(
            &sensors,
            extero_valid,
            Some(&scan),
            dx_local,
            dy_local,
            dyaw_local,
            target_com_height,
            upper_6dof,
            reserved_jump,
        )?;
        self.apply_targets_and_step(targets, telemetry, observation)
    }

    /// Backward-compatible alias for [`Self::step_rua_waypoint`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_waypoint(
        &mut self,
        extero_valid: f32,
        dx_local: f32,
        dy_local: f32,
        dyaw_local: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        reserved_jump: f32,
    ) -> Result<GooseV3StepResult, SimulationError> {
        self.step_rua_waypoint(
            extero_valid,
            dx_local,
            dy_local,
            dyaw_local,
            target_com_height,
            upper_6dof,
            reserved_jump,
        )
    }

    /// Executes one 50 Hz [`PickupGoal`] step via [`robot_minigame::goose::PickupGoalAdapter`]
    /// followed by two 100 Hz implicit-kd Rapier physics steps.
    pub fn step_pickup_goal(
        &mut self,
        extero_valid: f32,
        goal: &PickupGoal,
        state: &PickupStateInput,
    ) -> Result<(GooseV3StepResult, PickupCommandOutput), SimulationError> {
        let sensors = self.collect_sensor_input();
        let scan = self.world.query_height_scan_17x11(extero_valid);
        self.sync_system15_sensors((extero_valid > 0.5).then_some(&scan));
        let (targets, telemetry, observation, pickup_out) =
            self.controller
                .step_pickup_goal(&sensors, extero_valid, Some(&scan), goal, state)?;
        let step = self.apply_targets_and_step(targets, telemetry, observation)?;
        Ok((step, pickup_out))
    }

    /// Executes one 50 Hz tick of the active async [`ActionGoalRequest`] followed by two 100 Hz
    /// Rapier physics steps.
    pub fn step_active_goal(
        &mut self,
        extero_valid: f32,
        pickup_state: Option<&PickupStateInput>,
        refresh_lease: bool,
    ) -> Result<(GooseV3StepResult, ActionGoalFeedback), SimulationError> {
        let sensors = self.collect_sensor_input();
        let scan = self.world.query_height_scan_17x11(extero_valid);
        self.sync_system15_sensors((extero_valid > 0.5).then_some(&scan));
        let (targets, telemetry, observation, feedback) = self.controller.step_active_goal(
            &sensors,
            extero_valid,
            Some(&scan),
            pickup_state,
            refresh_lease,
        )?;
        let step = self.apply_targets_and_step(targets, telemetry, observation)?;
        Ok((step, feedback))
    }

    fn apply_joint_targets_with_torque_scale(
        &mut self,
        targets: &[f32; V3_NUM_JOINTS],
        torque_scale: f32,
    ) {
        if (torque_scale - 1.0).abs() <= 1.0e-6 {
            self.world.set_joint_targets(targets);
            return;
        }
        let scale = torque_scale.clamp(0.0, 1.0);
        for mapping in &self.world.joints {
            let Some((tree, link_id)) = self
                .world
                .world
                .multibody_joints
                .get_mut(mapping.joint_handle)
            else {
                continue;
            };
            let Some(link) = tree.link_mut(link_id) else {
                continue;
            };
            let target = targets[mapping.index].clamp(mapping.limits[0], mapping.limits[1]);
            link.joint
                .data
                .set_motor_model(JointAxis::AngX, MotorModel::ForceBased);
            link.joint
                .data
                .set_motor_position(JointAxis::AngX, target, mapping.kp, mapping.kd);
            // Scale each joint's own hardware limit (0.18..27.0 Nm), never a flat scalar.
            link.joint
                .data
                .set_motor_max_force(JointAxis::AngX, mapping.max_torque * scale);
        }
    }

    fn apply_targets_and_step(
        &mut self,
        targets: [f32; V3_NUM_JOINTS],
        telemetry: V3Telemetry,
        observation: [f32; V3_OBS_DIM],
    ) -> Result<GooseV3StepResult, SimulationError> {
        let torque_scale = self.controller.effective_torque_scale();
        self.apply_joint_targets_with_torque_scale(&targets, torque_scale);
        self.world.step_policy_50hz();
        Ok(GooseV3StepResult {
            targets,
            telemetry,
            observation,
            root_position_source_m: self.world.root_position_source_m(),
            foot_contact_forces_n: self.world.foot_contact_forces_n(),
            terrain_summary: self.world.terrain_hit_summary(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use robot_minigame::goose::{
        ActionGoalStatus, ClosureV3Actor, ConstantV3Actor, GooseVariant, PickupCargoKind,
        PickupOperation, PickupPhase, SKILL_PICKUP, SYSTEM15_SCHEMA_VERSION,
        SYSTEM15_TERRAIN_SUMMARY_KEYS, SYSTEM15_TOP_LEVEL_KEYS, V3_BEAK_AXIS,
        V3_EXTERO_VALID_INDEX, V3_HEIGHT_SCAN_NY, V3_HEIGHT_SCAN_START, V3_OBS_DIM, V3_SUBSTEPS,
        V3ControlMode, V3PolicySlot, default_handoff_bundle_root, find_default_v3_artifacts_root,
        v3_stand_pose,
    };

    use super::*;

    #[test]
    fn rapier_100hz_neutral_hold_stays_upright_and_quiet_beak() {
        let Some(root) = default_handoff_bundle_root() else {
            return;
        };
        let bundle = GooseBundle::load_from_bundle_root(&root, GooseVariant::Light)
            .expect("bundle loads cleanly");
        let mut runtime = GooseV3Runtime::from_bundle_neutral(
            &bundle,
            GooseWorldConfig::default(),
            V3SafetyConfig::default(),
            true,
        )
        .expect("runtime builds");
        runtime.world.add_flat_ground(-0.001, 6.0, 0.65);

        assert!(runtime.uses_100hz_implicit_kd());

        let mut last_res = None;
        for _ in 0..50 {
            let res = runtime
                .step_velocity(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("50Hz velocity step succeeds");
            assert_eq!(res.telemetry.active_policy, V3PolicySlot::NeutralHold);
            assert_eq!(res.telemetry.beak_target_rad, 0.0);
            assert!(res.telemetry.all_safe);
            assert!(res.observation.iter().all(|v| v.is_finite()));
            last_res = Some(res);
        }

        let final_res = last_res.expect("at least one step");
        assert_eq!(runtime.controller.tick_count(), 50);
        assert_eq!(runtime.world.physics_steps, (50 * V3_SUBSTEPS) as u64);
        assert!(final_res.telemetry.up_z > 0.85);
        assert!(final_res.terrain_summary.sole_contact_points >= 2);
        let s15 = runtime.export_system15_state();
        assert!(
            (0.28..=0.36).contains(&s15.com_height_m),
            "whole-body com_height_m in neutral stand must be ~0.326 m (got {})",
            s15.com_height_m
        );
        assert!(s15.positive_power_w.is_finite() && s15.positive_power_w >= 0.0);
        assert!(s15.hb_force_n.is_finite() && s15.hb_force_n < 1.0);
        // Verify all 5 canonical head/beak body names resolve cleanly against the Goose armature,
        // and that at least one monitored head/beak body carries a live Rapier collider.
        let mut hb_colliders = 0_usize;
        for name in GOOSE_HEAD_BEAK_BODY_NAMES {
            let handle = runtime
                .world
                .body_handles
                .get(name)
                .copied()
                .unwrap_or_else(|| panic!("missing Goose head/beak body handle `{name}`"));
            hb_colliders += runtime
                .world
                .world
                .colliders
                .iter()
                .filter(|(_, col)| col.parent() == Some(handle))
                .count();
        }
        assert!(
            hb_colliders >= 1,
            "at least one monitored head/beak body must carry an attached Rapier collider"
        );
    }

    #[test]
    fn rapier_458d_obs_height_scan_step_overhang_and_blind_masking() {
        let Some(root) = default_handoff_bundle_root() else {
            return;
        };
        let bundle = GooseBundle::load_from_bundle_root(&root, GooseVariant::Light)
            .expect("bundle loads cleanly");
        let mut runtime = GooseV3Runtime::from_bundle_neutral(
            &bundle,
            GooseWorldConfig::default(),
            V3SafetyConfig::default(),
            true,
        )
        .expect("runtime builds");
        runtime.world.add_flat_ground(-0.001, 6.0, 0.65);
        runtime
            .world
            .add_floor_box([0.60, 0.0, 0.049], [0.25, 0.50, 0.050], 0.65);
        runtime
            .world
            .add_overhang_beam([0.20, 0.0, 0.90], [0.40, 0.50, 0.04], 0.65);
        // Step once so Rapier's broad-phase BVH indexes newly inserted terrain colliders.
        runtime.world.step_physics_100hz();

        let perc = runtime
            .step_velocity(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .expect("perceptive step succeeds");
        assert!((perc.observation[V3_EXTERO_VALID_INDEX] - 1.0).abs() < 1.0e-6);

        // Center ray (ix=4 -> x=0.0, iy=5 -> y=0.0) hits floor rather than 0.90 m overhang,
        // while ahead step ray (ix=10 -> x=+0.60, iy=5 -> y=0.0) measures ~+0.10 m higher.
        let center_h = perc.observation[V3_HEIGHT_SCAN_START + 4 * V3_HEIGHT_SCAN_NY + 5];
        let step_h = perc.observation[V3_HEIGHT_SCAN_START + 10 * V3_HEIGHT_SCAN_NY + 5];
        assert!(
            (step_h - center_h - 0.10).abs() < 0.03,
            "step_h={step_h} center_h={center_h}"
        );

        // Distilled System 1.5 terrain_summary reports the ~0.10 m step ahead cleanly.
        let s15 = runtime.export_system15_state();
        assert_eq!(s15.schema_version, SYSTEM15_SCHEMA_VERSION);
        assert!(s15.terrain_summary.extero_valid);
        assert!(
            (s15.terrain_summary.ahead_max_step_m - 0.10).abs() < 0.03,
            "ahead_max_step={}",
            s15.terrain_summary.ahead_max_step_m
        );

        // Toggle blind -> extero_valid == 0.0 and entire 187-D scan slice is strictly zeroed.
        let blind = runtime
            .step_velocity(0.0, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
            .expect("blind step succeeds");
        assert_eq!(blind.observation[V3_EXTERO_VALID_INDEX], 0.0);
        assert!(
            blind.observation[V3_HEIGHT_SCAN_START..]
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(!runtime.export_system15_state().terrain_summary.extero_valid);
    }

    #[test]
    fn rapier_dual_policy_routing_hot_swap_rua_and_auto_standup() {
        let Some(root) = default_handoff_bundle_root() else {
            return;
        };
        let bundle = GooseBundle::load_from_bundle_root(&root, GooseVariant::Light)
            .expect("bundle loads cleanly");
        let safety = V3SafetyConfig {
            auto_standup_trigger_ticks: 3,
            standup_settle_ticks: 4,
            ..V3SafetyConfig::default()
        };
        let mut runtime =
            GooseV3Runtime::from_bundle_neutral(&bundle, GooseWorldConfig::default(), safety, true)
                .expect("runtime builds");
        runtime.world.add_flat_ground(-0.001, 6.0, 0.65);

        let captured_obs: Arc<Mutex<Vec<[f32; V3_OBS_DIM]>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = captured_obs.clone();
        let stand_target = v3_stand_pose(0.0).expect("stand pose");
        let loco_target = v3_stand_pose(0.18).expect("loco pose");

        runtime.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("mock_standup", stand_target).expect("standup"),
        )));
        runtime.hot_swap_locomotion(Some(Box::new(ClosureV3Actor::new(
            "spy_loco",
            move |obs: &[f32; V3_OBS_DIM]| {
                captured_clone.lock().expect("lock").push(*obs);
                Ok(loco_target)
            },
        ))));

        // RUA deadband selects Stand, far RUA waypoint selects Locomotion.
        let dead = runtime
            .step_rua_waypoint(1.0, 0.01, 0.01, 0.01, None, [0.0; 6], 0.0)
            .expect("rua deadband");
        assert_eq!(dead.telemetry.control_mode, V3ControlMode::RuaWaypoint);
        assert_eq!(dead.telemetry.policy_mode, GooseMode::Stand);
        assert_eq!(dead.telemetry.active_policy, V3PolicySlot::Locomotion);

        let moving = runtime
            .step_rua_waypoint(1.0, 1.2, 0.1, 0.2, None, [0.0; 6], 0.0)
            .expect("rua move");
        assert_eq!(moving.telemetry.policy_mode, GooseMode::Locomotion);
        assert!(moving.telemetry.cmd_vx > 0.4);
        assert_eq!(moving.targets[V3_BEAK_AXIS], 0.0);
        assert_eq!(captured_obs.lock().expect("lock").len(), 2);

        // Tip torso sideways in Rapier until auto-standup latches and routes to Standup slot.
        let mut standup_triggered = false;
        for _ in 0..60 {
            runtime.apply_torso_torque_source_nm([120.0, 0.0, 0.0]);
            let res = runtime
                .step_velocity(1.0, 0.0, 0.0, 0.0, None, [0.0; 6], 0.0, None)
                .expect("disturbed step");
            if res.telemetry.auto_standup_active {
                assert_eq!(res.telemetry.policy_mode, GooseMode::Standup);
                assert_eq!(res.telemetry.active_policy, V3PolicySlot::Standup);
                standup_triggered = true;
                break;
            }
        }
        assert!(
            standup_triggered,
            "auto-standup should engage when sustained roll drops torso up_z < 0.55"
        );
    }

    #[test]
    fn rapier_v3_outer_protocol_goals_lease_derate_pickup_and_system15_json() {
        let Some(root) = default_handoff_bundle_root() else {
            return;
        };
        let bundle = GooseBundle::load_from_bundle_root(&root, GooseVariant::Light)
            .expect("bundle loads cleanly");
        let safety = V3SafetyConfig {
            auto_standup_trigger_ticks: 3,
            standup_settle_ticks: 4,
            cmd_lease_timeout_s: 0.20,
            ..V3SafetyConfig::default()
        };
        let mut runtime =
            GooseV3Runtime::from_bundle_neutral(&bundle, GooseWorldConfig::default(), safety, true)
                .expect("runtime builds");
        runtime.world.add_flat_ground(-0.001, 6.0, 0.65);

        let stand_pose = v3_stand_pose(0.0).expect("stand");
        let pickup_pose = v3_stand_pose(0.18).expect("pickup");
        runtime.register_skill(
            SKILL_PICKUP,
            Box::new(ConstantV3Actor::new("mock_pickup", pickup_pose).expect("pickup")),
        );
        runtime.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("mock_standup", stand_pose).expect("standup"),
        )));

        // Enable torque derating + CAUTIOUS mode and execute a PickupGoal step.
        runtime.set_torque_derate_enabled(true);
        runtime.set_derate_level(DerateLevel::Cautious);
        let pickup_goal = PickupGoal {
            x_local: 0.80,
            y_local: 0.0,
            z_local: 0.04,
            yaw_local: 0.0,
            operation: PickupOperation::Pick,
            cargo_kind: PickupCargoKind::Blue,
            grasp_toggle: true,
        };
        let (pu_step, pu_out) = runtime
            .step_pickup_goal(1.0, &pickup_goal, &PickupStateInput::default())
            .expect("pickup goal step");
        assert_eq!(pu_step.telemetry.active_policy, V3PolicySlot::Pickup);
        assert_eq!(pu_step.telemetry.active_skill, "pickup");
        assert_eq!(pu_step.telemetry.derate_level, DerateLevel::Cautious);
        assert_eq!(pu_out.phase, PickupPhase::Approaching);

        // Send async ActionGoal and let the 0.20 s command lease expire without heartbeats.
        runtime.set_derate_level(DerateLevel::Normal);
        let fb = runtime
            .send_goal(ActionGoalRequest::waypoint(
                Some("rapier-wp-1".to_owned()),
                1.0,
                0.0,
                0.0,
            ))
            .expect("send goal");
        assert_eq!(fb.status, ActionGoalStatus::Active);

        let mut lease_tripped = false;
        for _ in 0..15 {
            let (_step, fb_tick) = runtime
                .step_active_goal(1.0, None, false)
                .expect("active tick");
            if fb_tick.status == ActionGoalStatus::SafeHold {
                assert_eq!(fb_tick.hold_reason.as_deref(), Some("cmd_lease_expired"));
                lease_tripped = true;
                break;
            }
        }
        assert!(
            lease_tripped,
            "lease watchdog should trip SAFE_HOLD in Rapier loop"
        );

        // Verify System 1.5 JSON export key order directly from live Rapier runtime.
        let json = runtime
            .export_system15_state_json()
            .expect("export system15 json");
        assert!(!json.contains("targets_rad"));
        let mut prev_pos = 0_usize;
        for key in SYSTEM15_TOP_LEVEL_KEYS {
            let needle = format!("\"{key}\":");
            let pos = json[prev_pos..]
                .find(&needle)
                .unwrap_or_else(|| panic!("missing key {key} after {prev_pos}"));
            prev_pos += pos + needle.len();
        }
        let ts_pos = json.find("\"terrain_summary\":{").expect("terrain_summary");
        let mut prev_t = ts_pos;
        for key in SYSTEM15_TERRAIN_SUMMARY_KEYS {
            let needle = format!("\"{key}\":");
            let pos = json[prev_t..]
                .find(&needle)
                .unwrap_or_else(|| panic!("missing terrain key {key}"));
            prev_t += pos + needle.len();
        }

        // Clear hold, verify clear_hold resets SAFE_HOLD -> IDLE, then verify live Rapier
        // fall preemption (ACTIVE pickup goal -> PREEMPTED_BY_STANDUP) on a clean upright spawn.
        runtime.clear_hold();
        assert_eq!(runtime.get_feedback().status, ActionGoalStatus::Idle);

        let fall_safety = V3SafetyConfig {
            auto_standup_trigger_ticks: 3,
            standup_settle_ticks: 4,
            // Allow passive joint compliance during external knock torque so fall detection
            // reaches auto-standup cleanly without tripping upright ROM abort mid-roll.
            post_stand_all18_rom_tol: 0.05,
            ..V3SafetyConfig::default()
        };
        let mut runtime_fall = GooseV3Runtime::from_bundle_neutral(
            &bundle,
            GooseWorldConfig::default(),
            fall_safety,
            true,
        )
        .expect("fall runtime builds");
        runtime_fall.world.add_flat_ground(-0.001, 6.0, 0.65);
        runtime_fall.register_skill(
            SKILL_PICKUP,
            Box::new(ConstantV3Actor::new("mock_pickup", pickup_pose).expect("pickup")),
        );
        runtime_fall.hot_swap_standup(Some(Box::new(
            ConstantV3Actor::new("mock_standup", stand_pose).expect("standup"),
        )));

        let fb_pu = runtime_fall
            .send_goal(ActionGoalRequest::pickup(
                Some("rapier-pu-2".to_owned()),
                pickup_goal,
            ))
            .expect("send pickup goal");
        assert_eq!(fb_pu.status, ActionGoalStatus::Active);

        let mut preempted = false;
        let mut last_up_z = 1.0_f32;
        for _ in 0..60 {
            if last_up_z > 0.40 {
                runtime_fall.apply_torso_torque_source_nm([80.0, 0.0, 0.0]);
            }
            let (step, fb_fall) = runtime_fall
                .step_active_goal(1.0, None, true)
                .expect("disturbed goal step");
            last_up_z = step.telemetry.up_z;
            if fb_fall.status == ActionGoalStatus::PreemptedByStandup {
                assert_eq!(fb_fall.active_skill, "standup");
                assert!(step.telemetry.auto_standup_active);
                preempted = true;
                break;
            }
        }
        assert!(
            preempted,
            "Rapier fall must preempt active pickup goal with PREEMPTED_BY_STANDUP"
        );
    }

    #[test]
    fn rapier_100hz_standup_onnx_closed_loop_when_ort_available() {
        let Some(bundle_root) = default_handoff_bundle_root() else {
            return;
        };
        let Some(art_root) = find_default_v3_artifacts_root() else {
            return;
        };
        let has_explicit_ort = std::env::var_os("ORT_DYLIB_PATH")
            .map(|p| PathBuf::from(p).is_file())
            .unwrap_or(false);
        if !has_explicit_ort {
            return;
        }
        let registry = GooseV3PolicyRegistry::discover(&art_root).expect("registry discovers");
        if registry.standup.is_none() {
            return;
        }

        let bundle = GooseBundle::load_from_bundle_root(&bundle_root, GooseVariant::Light)
            .expect("bundle loads cleanly");
        let mut runtime = GooseV3Runtime::from_bundle_and_registry(
            &bundle,
            GooseWorldConfig::default(),
            &registry,
            None,
            V3SafetyConfig::default(),
            true,
            true,
            true,
        )
        .expect("runtime builds with real ONNX");
        runtime.world.add_flat_ground(-0.001, 6.0, 0.65);

        for _ in 0..10 {
            let res = runtime
                .step_velocity(
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    None,
                    [0.0; 6],
                    0.0,
                    Some(GooseMode::Standup),
                )
                .expect("real standup ONNX step succeeds");
            assert_eq!(res.telemetry.active_policy, V3PolicySlot::Standup);
            assert_eq!(res.targets[V3_BEAK_AXIS], 0.0);
            assert!(res.targets.iter().all(|v| v.is_finite()));
        }
    }
}
