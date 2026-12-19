//! Rapier 0.35.3 100 Hz Goose V0.3R3 280 builder, terrain fixtures, and 17x11 height-scan raycaster.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use rapier3d::dynamics::{
    ImpulseJointHandle, IntegrationParameters, JointAxis, MotorModel, MultibodyJointHandle,
    RevoluteJoint, RevoluteJointBuilder, RigidBodyBuilder, RigidBodyHandle, SphericalJointBuilder,
    SpringCoefficients,
};
use rapier3d::geometry::{
    ColliderBuilder, ColliderHandle, Group, InteractionGroups, InteractionTestMode, Ray,
    SharedShape,
};
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::pipeline::{PhysicsWorld, QueryFilter};
use robot_minigame::basis::{
    engine_to_source_rotation, engine_to_source_vector, source_to_engine_vector,
};
use robot_minigame::goose::{
    GooseBodySpec, GooseBundle, V3_FOOT_CONTACT_FORCE_THRESHOLD_N, V3_HEIGHT_SCAN_DIM,
    V3_HEIGHT_SCAN_MAX_M, V3_HEIGHT_SCAN_MIN_M, V3_JOINT_ORDER, V3_NUM_JOINTS, V3_PHYSICS_DT,
    V3_PROPRIO_FRAME_DIM, V3_SUBSTEPS, build_v3_proprio_frame, proj_gravity_from_source_quat_wxyz,
    v3_height_scan_points_world, yaw_from_source_quat_wxyz,
};
use thiserror::Error;

/// Collision membership group for all Goose robot links (self-collision disabled).
pub const GOOSE_ROBOT_COLLISION_GROUP: Group = Group::GROUP_1;

/// Collision membership group for walkable terrain surfaces queried by the 17x11 height scan.
pub const GOOSE_FLOOR_TERRAIN_GROUP: Group = Group::GROUP_2;

/// Collision membership group for overhead beams (`0.28..0.38` m) ignored by floor raycasts.
pub const GOOSE_OVERHANG_TERRAIN_GROUP: Group = Group::GROUP_3;

/// Errors raised while building or stepping a Goose Rapier world.
#[derive(Debug, Error)]
pub enum SimulationError {
    /// Underlying robot contract or bundle asset error.
    #[error("robot definition error: {0}")]
    Robot(#[from] robot_minigame::RobotError),
    /// Missing body or joint linkage inside the bundle specification.
    #[error("missing Goose assembly element: {0}")]
    MissingElement(String),
    /// Invalid numerical parameter (non-finite mass, inertia, or dt).
    #[error("invalid physical parameter: {0}")]
    InvalidParameter(&'static str),
}

/// Strategy used to attach left and right foot sole colliders onto `ankle_roll`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GooseSoleGeometry {
    /// Loads the frozen `flat_rounded_sole.obj` vertices when available, falling back to box sole.
    #[default]
    RoundedConvexHullOrBox,
    /// Exact 17.6 cm x 8.8 cm x 1.208 cm cuboid matching the sole bounding footprint.
    FlatBox,
}

/// Configuration knobs for spawning Goose in Rapier at 100 Hz.
#[derive(Debug, Clone)]
pub struct GooseWorldConfig {
    /// Integration timestep in seconds (defaults to `V3_PHYSICS_DT = 0.010` s).
    pub dt_s: f32,
    /// Velocity/position constraint solver iterations per 100 Hz step.
    pub num_solver_iterations: usize,
    /// Internal PGS iterations per contact/joint constraint pass.
    pub num_internal_pgs_iterations: usize,
    /// Gravity vector in Rapier Y-up coordinates (`[0, -9.81, 0]`).
    pub gravity_engine: [f32; 3],
    /// Welds the `torso` root body in world space (used for zero-gravity joint step response).
    pub fixed_root: bool,
    /// Additional translation applied to torso spawn position in MuJoCo Z-up coordinates (m).
    pub root_offset_source_m: [f32; 3],
    /// Initial joint angles (rad) applied via forward kinematics at spawn.
    pub initial_qpos: [f32; V3_NUM_JOINTS],
    /// Initial motor targets (rad) for the 18 driven joints.
    pub initial_targets: [f32; V3_NUM_JOINTS],
    /// Multiplicative scale applied to contract `kp` stiffness across all 18 motors.
    pub stiffness_scale: f32,
    /// Multiplicative scale applied to contract `kd` damping across all 18 motors.
    pub damping_scale: f32,
    /// Friction coefficient applied to foot soles (`0.65` in frozen MuJoCo model).
    pub sole_friction: f32,
    /// Minimum principal inertia floor (kg*m^2) to guard near-zero passive linkages.
    pub min_principal_inertia: f32,
    /// Includes `beak_hinge`, `beak_coupler_link`, and `beak_distal_pin` closed-loop linkage.
    pub enable_beak_linkage: bool,
    /// Foot sole collider shape selection.
    pub sole_geometry: GooseSoleGeometry,
}

impl Default for GooseWorldConfig {
    fn default() -> Self {
        Self {
            dt_s: V3_PHYSICS_DT as f32,
            num_solver_iterations: 4,
            num_internal_pgs_iterations: 8,
            gravity_engine: [0.0, -9.81, 0.0],
            fixed_root: false,
            root_offset_source_m: [0.0, 0.0, 0.0],
            initial_qpos: [0.0; V3_NUM_JOINTS],
            initial_targets: [0.0; V3_NUM_JOINTS],
            stiffness_scale: 1.0,
            damping_scale: 1.0,
            sole_friction: 0.65,
            min_principal_inertia: 1.0e-6,
            enable_beak_linkage: true,
            sole_geometry: GooseSoleGeometry::RoundedConvexHullOrBox,
        }
    }
}

/// Handle mapping from one driven Goose joint axis (`0..18`) to its Rapier multibody link.
#[derive(Debug, Clone, Copy)]
pub struct GooseJointHandleMapping {
    /// Zero-based index inside `V3_JOINT_ORDER`.
    pub index: usize,
    /// Parent rigid body handle in `PhysicsWorld::bodies`.
    pub parent_body: RigidBodyHandle,
    /// Child rigid body handle in `PhysicsWorld::bodies`.
    pub child_body: RigidBodyHandle,
    /// Multibody joint handle linking parent and child.
    pub joint_handle: MultibodyJointHandle,
    /// Generalized velocity / coordinate slot inside the multibody tree.
    pub dof_slot: usize,
    /// Axis direction in the parent body's Rapier local frame.
    pub parent_axis: Vector,
    /// Proportional stiffness `kp` active on this motor.
    pub kp: f32,
    /// Implicit velocity damping `kd` active on this motor.
    pub kd: f32,
    /// Peak torque clamp (N*m).
    pub max_torque: f32,
    /// Hard mechanical limits `[lo, hi]` (rad).
    pub limits: [f32; 2],
}

/// Aggregate contact/raycast telemetry for terrain calibration checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainHitSummary {
    /// Minimum world Y height (Rapier Y-up / source Z-up) across sole corners (m).
    pub min_sole_y_m: f32,
    /// Maximum positive contact penetration depth across active foot-terrain manifolds (m).
    pub solver_max_penetration_m: f32,
    /// Total active contact manifold points on foot soles.
    pub sole_contact_points: usize,
}

/// Live Rapier 0.35.3 simulation instance of Goose V0.3R3 280 configured for 100 Hz control.
pub struct GooseRapierWorld {
    /// Underlying Rapier physics world.
    pub world: PhysicsWorld,
    /// Active simulation configuration.
    pub config: GooseWorldConfig,
    /// Root `torso` rigid body handle.
    pub torso_body: RigidBodyHandle,
    /// Optional handle lookup from link body name to Rapier `RigidBodyHandle`.
    pub body_handles: HashMap<String, RigidBodyHandle>,
    /// Ordered 18 driven joint mappings matching `V3_JOINT_ORDER`.
    pub joints: Vec<GooseJointHandleMapping>,
    /// Optional closed-loop pin joint closing `beak_hinge <-> beak_coupler_link`.
    pub beak_loop_joint: Option<ImpulseJointHandle>,
    /// Right and left ankle-roll sole collider handles `[right, left]`.
    pub sole_colliders: [ColliderHandle; 2],
    /// Walkable terrain colliders attached to this world.
    pub floor_colliders: Vec<ColliderHandle>,
    /// Overhead overhang colliders (excluded from height scan).
    pub overhang_colliders: Vec<ColliderHandle>,
    /// Cumulative 100 Hz physics steps executed.
    pub physics_steps: u64,
}

impl GooseRapierWorld {
    /// Assembles a complete Goose multibody and initial colliders from a frozen `GooseBundle`.
    pub fn from_bundle(
        bundle: &GooseBundle,
        config: GooseWorldConfig,
    ) -> Result<Self, SimulationError> {
        if !config.dt_s.is_finite() || config.dt_s <= 0.0 {
            return Err(SimulationError::InvalidParameter(
                "dt_s must be positive finite",
            ));
        }

        let mut world = PhysicsWorld::new();
        world.gravity = Vector::new(
            config.gravity_engine[0],
            config.gravity_engine[1],
            config.gravity_engine[2],
        );
        let mut params = IntegrationParameters::default();
        params.dt = config.dt_s;
        params.num_solver_iterations = config.num_solver_iterations.max(1);
        params.num_internal_pgs_iterations = config.num_internal_pgs_iterations.max(1);
        params.contact_softness = SpringCoefficients::new(60.0, 1.0);
        params.static_contact_softness = SpringCoefficients::new(120.0, 1.0);
        world.integration_parameters = params;

        let mut body_handles = HashMap::<String, RigidBodyHandle>::new();
        let mut body_world_poses = HashMap::<String, Pose>::new();
        let mut joint_mappings = Vec::<GooseJointHandleMapping>::with_capacity(V3_NUM_JOINTS);

        let torso_spec = bundle
            .body("torso")
            .ok_or_else(|| SimulationError::MissingElement("torso body".into()))?;
        let torso_spawn_source = [
            bundle.torso_spawn_pos_m[0] + f64::from(config.root_offset_source_m[0]),
            bundle.torso_spawn_pos_m[1] + f64::from(config.root_offset_source_m[1]),
            bundle.torso_spawn_pos_m[2] + f64::from(config.root_offset_source_m[2]),
        ];
        let torso_pos_r = vec3_source_to_engine(torso_spawn_source);
        let torso_pose = Pose::from_parts(torso_pos_r, Rotation::IDENTITY);
        let torso_mass = build_mass_properties(torso_spec, config.min_principal_inertia)?;
        let torso_builder = if config.fixed_root {
            RigidBodyBuilder::fixed()
        } else {
            RigidBodyBuilder::dynamic()
        };
        let torso_handle = world.bodies.insert(
            torso_builder
                .pose(torso_pose)
                .additional_mass_properties(torso_mass)
                .linear_damping(0.0)
                .angular_damping(0.0)
                .can_sleep(false)
                .build(),
        );
        body_handles.insert("torso".into(), torso_handle);
        body_world_poses.insert("torso".into(), torso_pose);

        struct PendingLink<'a> {
            index: Option<usize>,
            name: &'a str,
            parent_name: &'a str,
            joint_handle: MultibodyJointHandle,
            damping: f32,
            armature: f32,
            parent_body: RigidBodyHandle,
            child_body: RigidBodyHandle,
            parent_axis: Vector,
            kp: f32,
            kd: f32,
            max_torque: f32,
            limits: [f32; 2],
        }
        let mut pending = Vec::<PendingLink<'_>>::new();

        // Insert all 18 driven joints in topological parent-before-child order.
        for (idx, j) in bundle.joints.iter().enumerate() {
            debug_assert_eq!(j.name, V3_JOINT_ORDER[idx]);
            let parent_spec = bundle
                .body(&j.parent)
                .ok_or_else(|| SimulationError::MissingElement(j.parent.clone()))?;
            let child_spec = bundle
                .body(&j.name)
                .ok_or_else(|| SimulationError::MissingElement(j.name.clone()))?;
            let parent_handle = *body_handles.get(&j.parent).ok_or_else(|| {
                SimulationError::MissingElement(format!("parent handle missing: {}", j.parent))
            })?;
            let parent_pose = *body_world_poses.get(&j.parent).ok_or_else(|| {
                SimulationError::MissingElement(format!("parent pose missing: {}", j.parent))
            })?;

            let p0 = parent_spec.origin_world_zero_m();
            let c0 = child_spec.origin_world_zero_m();
            let pivot = j.pivot_world_at_zero_m;
            let anchor1_r =
                vec3_source_to_engine([pivot[0] - p0[0], pivot[1] - p0[1], pivot[2] - p0[2]]);
            let anchor2_r =
                vec3_source_to_engine([pivot[0] - c0[0], pivot[1] - c0[1], pivot[2] - c0[2]]);
            let axis_r = vec3_source_to_engine(j.axis_parent).normalize();
            let target0 =
                config.initial_targets[idx].clamp(j.range_rad[0] as f32, j.range_rad[1] as f32);
            let child_pose =
                parent_pose * Pose::from_parts(anchor1_r - anchor2_r, Rotation::IDENTITY);

            let child_mass = build_mass_properties(child_spec, config.min_principal_inertia)?;
            let child_handle = world.bodies.insert(
                RigidBodyBuilder::dynamic()
                    .pose(child_pose)
                    .additional_mass_properties(child_mass)
                    .linear_damping(0.0)
                    .angular_damping(0.0)
                    .can_sleep(false)
                    .build(),
            );
            body_handles.insert(j.name.clone(), child_handle);
            body_world_poses.insert(j.name.clone(), child_pose);

            let kp = (j.kp_nm_rad as f32) * config.stiffness_scale;
            let kd = (j.kd_nm_s_rad as f32) * config.damping_scale;
            let max_torque = j.torque_peak_limit_nm as f32;
            let limits = [j.range_rad[0] as f32, j.range_rad[1] as f32];

            let rev = RevoluteJointBuilder::new(axis_r)
                .local_anchor1(anchor1_r)
                .local_anchor2(anchor2_r)
                .limits(limits)
                .contacts_enabled(false)
                .motor_model(MotorModel::ForceBased)
                .motor_position(target0, kp, kd)
                .motor_max_force(max_torque)
                .build();

            let j_handle = world
                .multibody_joints
                .insert(parent_handle, child_handle, rev, true)
                .ok_or_else(|| {
                    SimulationError::MissingElement(format!(
                        "failed to insert multibody joint {}",
                        j.name
                    ))
                })?;

            pending.push(PendingLink {
                index: Some(idx),
                name: j.name.as_str(),
                parent_name: j.parent.as_str(),
                joint_handle: j_handle,
                damping: j.damping_nm_s_rad as f32,
                armature: j.armature_kg_m2 as f32,
                parent_body: parent_handle,
                child_body: child_handle,
                parent_axis: axis_r,
                kp,
                kd,
                max_torque,
                limits,
            });
        }

        // Attach passive beak linkage bodies (`beak_hinge` on `head_roll` and `beak_coupler_link`
        // on `beak_input_rotor`) plus the `beak_distal_pin` spherical closure if enabled.
        let mut beak_loop_joint = None;
        if config.enable_beak_linkage {
            let head_roll = bundle
                .body("head_roll")
                .ok_or_else(|| SimulationError::MissingElement("head_roll".into()))?;
            let beak_rotor = bundle
                .body("beak_input_rotor")
                .ok_or_else(|| SimulationError::MissingElement("beak_input_rotor".into()))?;
            let beak_hinge = bundle
                .body("beak_hinge")
                .ok_or_else(|| SimulationError::MissingElement("beak_hinge".into()))?;
            let beak_coupler = bundle
                .body("beak_coupler_link")
                .ok_or_else(|| SimulationError::MissingElement("beak_coupler_link".into()))?;

            let pitch_axis_r = vec3_source_to_engine([0.0, 1.0, 0.0]).normalize();

            let head_handle = *body_handles
                .get("head_roll")
                .ok_or_else(|| SimulationError::MissingElement("head_roll handle".into()))?;
            let head_pose = body_world_poses["head_roll"];
            let hinge_anchor1_r = diff_vec_engine(
                beak_hinge.origin_world_zero_m(),
                head_roll.origin_world_zero_m(),
            );
            let hinge_pose = head_pose * Pose::from_parts(hinge_anchor1_r, Rotation::IDENTITY);
            let hinge_handle = world.bodies.insert(
                RigidBodyBuilder::dynamic()
                    .pose(hinge_pose)
                    .additional_mass_properties(build_mass_properties(
                        beak_hinge,
                        config.min_principal_inertia,
                    )?)
                    .linear_damping(0.0)
                    .angular_damping(0.0)
                    .can_sleep(false)
                    .build(),
            );
            body_handles.insert("beak_hinge".into(), hinge_handle);
            body_world_poses.insert("beak_hinge".into(), hinge_pose);

            let hinge_rev = RevoluteJointBuilder::new(pitch_axis_r)
                .local_anchor1(hinge_anchor1_r)
                .local_anchor2(Vector::ZERO)
                .limits([0.0, 0.35])
                .contacts_enabled(false)
                .build();
            let hinge_jh = world
                .multibody_joints
                .insert(head_handle, hinge_handle, hinge_rev, true)
                .ok_or_else(|| {
                    SimulationError::MissingElement("beak_hinge multibody link".into())
                })?;
            pending.push(PendingLink {
                index: None,
                name: "beak_hinge",
                parent_name: "head_roll",
                joint_handle: hinge_jh,
                damping: 0.01,
                armature: 1.0e-5,
                parent_body: head_handle,
                child_body: hinge_handle,
                parent_axis: pitch_axis_r,
                kp: 0.0,
                kd: 0.0,
                max_torque: 0.0,
                limits: [0.0, 0.35],
            });

            let rotor_handle = *body_handles
                .get("beak_input_rotor")
                .ok_or_else(|| SimulationError::MissingElement("beak_input_rotor handle".into()))?;
            let rotor_pose = body_world_poses["beak_input_rotor"];
            let coupler_anchor1_r = diff_vec_engine(
                beak_coupler.origin_world_zero_m(),
                beak_rotor.origin_world_zero_m(),
            );
            let coupler_pose = rotor_pose * Pose::from_parts(coupler_anchor1_r, Rotation::IDENTITY);
            let coupler_handle = world.bodies.insert(
                RigidBodyBuilder::dynamic()
                    .pose(coupler_pose)
                    .additional_mass_properties(build_mass_properties(
                        beak_coupler,
                        config.min_principal_inertia,
                    )?)
                    .linear_damping(0.0)
                    .angular_damping(0.0)
                    .can_sleep(false)
                    .build(),
            );
            body_handles.insert("beak_coupler_link".into(), coupler_handle);
            body_world_poses.insert("beak_coupler_link".into(), coupler_pose);

            let coupler_rev = RevoluteJointBuilder::new(pitch_axis_r)
                .local_anchor1(coupler_anchor1_r)
                .local_anchor2(Vector::ZERO)
                .contacts_enabled(false)
                .build();
            let coupler_jh = world
                .multibody_joints
                .insert(rotor_handle, coupler_handle, coupler_rev, true)
                .ok_or_else(|| {
                    SimulationError::MissingElement("beak_coupler_link multibody link".into())
                })?;
            pending.push(PendingLink {
                index: None,
                name: "beak_coupler_link",
                parent_name: "beak_input_rotor",
                joint_handle: coupler_jh,
                damping: 0.001,
                armature: 1.0e-5,
                parent_body: rotor_handle,
                child_body: coupler_handle,
                parent_axis: pitch_axis_r,
                kp: 0.0,
                kd: 0.0,
                max_torque: 0.0,
                limits: [-std::f32::consts::PI, std::f32::consts::PI],
            });

            // Closed-loop spherical pin matching MuJoCo <connect> equality `beak_distal_pin`.
            let pin_hinge_local = vec3_source_to_engine([-0.023_065_752, 0.035, 0.018_978_619]);
            let pin_coupler_local = vec3_source_to_engine([0.014_796_248, 0.035, -0.002_462_381]);
            let pin_joint = SphericalJointBuilder::new()
                .local_anchor1(pin_hinge_local)
                .local_anchor2(pin_coupler_local)
                .contacts_enabled(false)
                .build();
            beak_loop_joint = Some(world.impulse_joints.insert(
                hinge_handle,
                coupler_handle,
                pin_joint,
                true,
            ));
        }

        // Synchronize root DOF type (fixed vs free) before caching assembly_id slots.
        if let Some(first) = pending.first() {
            let (tree, _) = world
                .multibody_joints
                .get_mut(first.joint_handle)
                .ok_or_else(|| {
                    SimulationError::MissingElement("missing Goose articulation".into())
                })?;
            tree.forward_kinematics(&world.bodies, true);
            if !config.fixed_root {
                tree.root_mut().joint.set_unit_rotation_maintenance(true);
            }
        }

        // Write damping & armature into each assembled Multibody tree slot.
        for item in &pending {
            let _ = (item.name, item.parent_name);
            let (tree, link_id) = world
                .multibody_joints
                .get_mut(item.joint_handle)
                .ok_or_else(|| {
                    SimulationError::MissingElement(format!("missing link {}", item.name))
                })?;
            let slot = tree
                .link(link_id)
                .ok_or_else(|| {
                    SimulationError::MissingElement(format!("missing link id {}", item.name))
                })?
                .assembly_id();
            tree.damping_mut()[slot] = item.damping;
            tree.armature_mut()[slot] = item.armature;
            if let Some(index) = item.index {
                joint_mappings.push(GooseJointHandleMapping {
                    index,
                    parent_body: item.parent_body,
                    child_body: item.child_body,
                    joint_handle: item.joint_handle,
                    dof_slot: slot,
                    parent_axis: item.parent_axis,
                    kp: item.kp,
                    kd: item.kd,
                    max_torque: item.max_torque,
                    limits: item.limits,
                });
            }
        }
        joint_mappings.sort_by_key(|m| m.index);

        // Attach foot sole colliders + primary safety body colliders in `GOOSE_ROBOT_COLLISION_GROUP`.
        let robot_groups = InteractionGroups::new(
            GOOSE_ROBOT_COLLISION_GROUP,
            Group::ALL ^ GOOSE_ROBOT_COLLISION_GROUP,
            InteractionTestMode::And,
        );
        let right_sole_shape =
            resolve_sole_shape(bundle, "right_flat_rounded_sole.obj", config.sole_geometry);
        let left_sole_shape =
            resolve_sole_shape(bundle, "left_flat_rounded_sole.obj", config.sole_geometry);

        let right_ankle_body = body_handles["right_ankle_roll"];
        let left_ankle_body = body_handles["left_ankle_roll"];
        let right_sole = world.colliders.insert_with_parent(
            ColliderBuilder::new(right_sole_shape)
                .density(0.0)
                .friction(config.sole_friction)
                .restitution(0.0)
                .collision_groups(robot_groups)
                .build(),
            right_ankle_body,
            &mut world.bodies,
        );
        let left_sole = world.colliders.insert_with_parent(
            ColliderBuilder::new(left_sole_shape)
                .density(0.0)
                .friction(config.sole_friction)
                .restitution(0.0)
                .collision_groups(robot_groups)
                .build(),
            left_ankle_body,
            &mut world.bodies,
        );

        attach_protective_body_colliders(
            &mut world,
            &body_handles,
            robot_groups,
            config.sole_friction,
        );

        for &body in body_handles.values() {
            world.bodies[body].recompute_mass_properties_from_colliders(&world.colliders);
        }

        if let Some(first) = joint_mappings.first() {
            let (tree, _) = world
                .multibody_joints
                .get_mut(first.joint_handle)
                .ok_or_else(|| {
                    SimulationError::MissingElement("missing Goose articulation".into())
                })?;
            let mut displacement = vec![0.0_f32; tree.ndofs()];
            for m in &joint_mappings {
                displacement[m.dof_slot] =
                    config.initial_qpos[m.index].clamp(m.limits[0], m.limits[1]);
            }
            tree.apply_displacements(&displacement);
            tree.forward_kinematics(&world.bodies, false);
            tree.update_rigid_bodies(&mut world.bodies, true);
            world
                .bodies
                .propagate_modified_body_positions_to_colliders(&mut world.colliders);
        }

        Ok(Self {
            world,
            config,
            torso_body: torso_handle,
            body_handles,
            joints: joint_mappings,
            beak_loop_joint,
            sole_colliders: [right_sole, left_sole],
            floor_colliders: Vec::new(),
            overhang_colliders: Vec::new(),
            physics_steps: 0,
        })
    }

    /// Adds a large walkable flat ground slab whose top surface sits at source `z = surface_z_source_m`.
    pub fn add_flat_ground(
        &mut self,
        surface_z_source_m: f32,
        half_extent_m: f32,
        friction: f32,
    ) -> ColliderHandle {
        let half_thickness = 0.05_f32;
        let center_y = surface_z_source_m - half_thickness;
        let collider = ColliderBuilder::cuboid(half_extent_m, half_thickness, half_extent_m)
            .translation(Vector::new(0.0, center_y, 0.0))
            .friction(friction)
            .restitution(0.0)
            .collision_groups(InteractionGroups::new(
                GOOSE_FLOOR_TERRAIN_GROUP,
                Group::ALL ^ GOOSE_OVERHANG_TERRAIN_GROUP,
                InteractionTestMode::And,
            ))
            .build();
        let handle = self.world.colliders.insert(collider);
        self.floor_colliders.push(handle);
        handle
    }

    /// Adds a walkable ramp box tilted around source `Y` (`slope_deg > 0` climbs uphill toward `+X`).
    pub fn add_ramp_box(
        &mut self,
        surface_ref_source_m: [f32; 3],
        slope_deg: f32,
        half_len_x: f32,
        half_width_y: f32,
        friction: f32,
    ) -> ColliderHandle {
        // Uphill toward +X means rotating by -slope_deg around +Y_source (+slope_deg around -Z_engine?
        // Check: v_r = [x, z, -y]; Y_source = -Z_engine. Positive theta around Y_source (-Z_engine) =
        // Rotation::from_axis_angle(Vector::NEG_Z, theta). For uphill toward +X, z_source = +x * tan(|slope|),
        // so use theta_around_y_source = -slope_deg.to_radians()).
        let th = -slope_deg.to_radians();
        let axis_r = Vector::NEG_Z;
        let rot = Rotation::from_axis_angle(axis_r, th);
        let normal_source = [th.sin(), 0.0, th.cos()];
        let half_thickness = 0.05_f32;
        let p_ref_r = Vector::new(
            surface_ref_source_m[0],
            surface_ref_source_m[2],
            -surface_ref_source_m[1],
        );
        let n_r = Vector::new(normal_source[0], normal_source[2], -normal_source[1]);
        let center_r = p_ref_r - n_r * half_thickness;

        let collider = ColliderBuilder::cuboid(half_len_x, half_thickness, half_width_y)
            .position(Pose::from_parts(center_r, rot))
            .friction(friction)
            .restitution(0.0)
            .collision_groups(InteractionGroups::new(
                GOOSE_FLOOR_TERRAIN_GROUP,
                Group::ALL ^ GOOSE_OVERHANG_TERRAIN_GROUP,
                InteractionTestMode::And,
            ))
            .build();
        let handle = self.world.colliders.insert(collider);
        self.floor_colliders.push(handle);
        handle
    }

    /// Adds an axis-aligned walkable stair or stepping-stone box expressed in source Z-up coordinates.
    pub fn add_floor_box(
        &mut self,
        center_source_m: [f32; 3],
        half_extents_source_m: [f32; 3],
        friction: f32,
    ) -> ColliderHandle {
        let center_r = Vector::new(center_source_m[0], center_source_m[2], -center_source_m[1]);
        let collider = ColliderBuilder::cuboid(
            half_extents_source_m[0],
            half_extents_source_m[2],
            half_extents_source_m[1],
        )
        .translation(center_r)
        .friction(friction)
        .restitution(0.0)
        .collision_groups(InteractionGroups::new(
            GOOSE_FLOOR_TERRAIN_GROUP,
            Group::ALL ^ GOOSE_OVERHANG_TERRAIN_GROUP,
            InteractionTestMode::And,
        ))
        .build();
        let handle = self.world.colliders.insert(collider);
        self.floor_colliders.push(handle);
        handle
    }

    /// Adds an overhead overhang collider (`0.28..0.38` m) that collides with robot links
    /// but is strictly excluded from floor height-scan raycasts.
    pub fn add_overhang_beam(
        &mut self,
        center_source_m: [f32; 3],
        half_extents_source_m: [f32; 3],
        friction: f32,
    ) -> ColliderHandle {
        let center_r = Vector::new(center_source_m[0], center_source_m[2], -center_source_m[1]);
        let collider = ColliderBuilder::cuboid(
            half_extents_source_m[0],
            half_extents_source_m[2],
            half_extents_source_m[1],
        )
        .translation(center_r)
        .friction(friction)
        .restitution(0.0)
        .collision_groups(InteractionGroups::new(
            GOOSE_OVERHANG_TERRAIN_GROUP,
            GOOSE_ROBOT_COLLISION_GROUP,
            InteractionTestMode::And,
        ))
        .build();
        let handle = self.world.colliders.insert(collider);
        self.overhang_colliders.push(handle);
        handle
    }

    /// Updates target joint positions (clamped inside each joint's hard mechanical stops).
    pub fn set_joint_targets(&mut self, targets: &[f32; V3_NUM_JOINTS]) {
        for mapping in &self.joints {
            let Some((tree, link_id)) = self.world.multibody_joints.get_mut(mapping.joint_handle)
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
            link.joint
                .data
                .set_motor_max_force(JointAxis::AngX, mapping.max_torque);
        }
    }

    /// Advances the Rapier physics world by one 100 Hz step (`dt = config.dt_s`).
    pub fn step_physics_100hz(&mut self) {
        self.world.step();
        self.physics_steps += 1;
    }

    /// Advances one 50 Hz policy step (`V3_SUBSTEPS = 2` x 100 Hz steps).
    pub fn step_policy_50hz(&mut self) {
        for _ in 0..V3_SUBSTEPS {
            self.step_physics_100hz();
        }
    }

    /// Reads the 18 driven joint angles (rad) directly from parent/child Rapier poses.
    #[must_use]
    pub fn joint_positions(&self) -> [f32; V3_NUM_JOINTS] {
        let mut out = [0.0_f32; V3_NUM_JOINTS];
        for mapping in &self.joints {
            let Some((tree, link_id)) = self.world.multibody_joints.get(mapping.joint_handle)
            else {
                continue;
            };
            let Some(link) = tree.link(link_id) else {
                continue;
            };
            let Some(rb1) = self.world.bodies.get(mapping.parent_body) else {
                continue;
            };
            let Some(rb2) = self.world.bodies.get(mapping.child_body) else {
                continue;
            };
            let rev = RevoluteJoint {
                data: link.joint().data,
            };
            out[mapping.index] = rev.angle(rb1.rotation(), rb2.rotation());
        }
        out
    }

    /// Reads the 18 driven joint angular velocities (rad/s) along each hinge axis.
    #[must_use]
    pub fn joint_velocities(&self) -> [f32; V3_NUM_JOINTS] {
        let mut out = [0.0_f32; V3_NUM_JOINTS];
        for mapping in &self.joints {
            let Some(rb1) = self.world.bodies.get(mapping.parent_body) else {
                continue;
            };
            let Some(rb2) = self.world.bodies.get(mapping.child_body) else {
                continue;
            };
            let axis_world = *rb1.rotation() * mapping.parent_axis;
            out[mapping.index] = (rb2.angvel() - rb1.angvel()).dot(axis_world);
        }
        out
    }

    /// Returns the torso root position `[x, y, z]` in MuJoCo source Z-up coordinates (m).
    #[must_use]
    pub fn root_position_source_m(&self) -> [f32; 3] {
        let pos = self.world.bodies[self.torso_body].translation();
        engine_to_source_vector([pos.x, pos.y, pos.z])
    }

    /// Returns the torso orientation `[w, x, y, z]` in MuJoCo source coordinates.
    #[must_use]
    pub fn root_quat_wxyz(&self) -> [f32; 4] {
        let rot = self.world.bodies[self.torso_body]
            .rotation()
            .normalize()
            .to_array();
        engine_to_source_rotation(rot).unwrap_or([1.0, 0.0, 0.0, 0.0])
    }

    /// Returns `[roll, pitch, yaw]` (rad) of the torso in source Z-up coordinates.
    #[must_use]
    pub fn root_rpy_rad(&self) -> [f32; 3] {
        let [w, x, y, z] = self.root_quat_wxyz();
        let roll = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
        let pitch = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
        let yaw = yaw_from_source_quat_wxyz([w, x, y, z]);
        [roll, pitch, yaw]
    }

    /// Casts the ego-yaw `17 x 11` downward height-scan via Rapier's `QueryPipeline`,
    /// strictly filtering walkable floor terrain (`GOOSE_FLOOR_TERRAIN_GROUP`) and ignoring
    /// robot colliders and overhead overhang beams (`GOOSE_OVERHANG_TERRAIN_GROUP`).
    #[must_use]
    pub fn query_height_scan_17x11(&self, extero_valid: f32) -> [f32; V3_HEIGHT_SCAN_DIM] {
        if extero_valid <= 0.5 {
            return [0.0_f32; V3_HEIGHT_SCAN_DIM];
        }
        let root_source = self.root_position_source_m();
        let yaw = yaw_from_source_quat_wxyz(self.root_quat_wxyz());
        let points_world = v3_height_scan_points_world([root_source[0], root_source[1]], yaw);
        let ray_start_y = root_source[2] + 1.5;

        let filter = QueryFilter::default().groups(InteractionGroups::new(
            Group::ALL,
            GOOSE_FLOOR_TERRAIN_GROUP,
            InteractionTestMode::And,
        ));
        let qp = self.world.query_pipeline_with_filter(filter);

        let mut scan = [V3_HEIGHT_SCAN_MIN_M; V3_HEIGHT_SCAN_DIM];
        let dir = Vector::new(0.0, -1.0, 0.0);
        for (i, [wx, wy_source]) in points_world.into_iter().enumerate() {
            let ray = Ray::new(Vector::new(wx, ray_start_y, -wy_source), dir);
            if let Some((_collider, toi)) = qp.cast_ray(&ray, 3.5, true) {
                let hit_z_source = ray_start_y - toi;
                let rel_z = hit_z_source - root_source[2];
                scan[i] = rel_z.clamp(V3_HEIGHT_SCAN_MIN_M, V3_HEIGHT_SCAN_MAX_M);
            }
        }
        scan
    }

    /// Computes total normal contact force magnitude `[left_n, right_n]` (N) on foot soles.
    #[must_use]
    pub fn foot_contact_forces_n(&self) -> [f32; 2] {
        let dt = self.world.integration_parameters.dt.max(1.0e-6);
        let [right_sole, left_sole] = self.sole_colliders;
        let mut left_f = 0.0_f32;
        let mut right_f = 0.0_f32;
        for pair in self.world.contact_pairs() {
            if !pair.has_any_active_contact() {
                continue;
            }
            let force_mag = pair.total_impulse_magnitude() / dt;
            if pair.collider1 == left_sole || pair.collider2 == left_sole {
                left_f += force_mag;
            }
            if pair.collider1 == right_sole || pair.collider2 == right_sole {
                right_f += force_mag;
            }
        }
        [left_f, right_f]
    }

    /// Builds one 64-D proprioception frame directly from the live Rapier state.
    #[must_use]
    pub fn build_proprio_frame(
        &self,
        previous_action: &[f32; V3_NUM_JOINTS],
        neutral: &[f32; V3_NUM_JOINTS],
        gait_clock: [f32; 2],
    ) -> [f32; V3_PROPRIO_FRAME_DIM] {
        let root = &self.world.bodies[self.torso_body];
        let quat_wxyz = self.root_quat_wxyz();
        let proj_grav = proj_gravity_from_source_quat_wxyz(quat_wxyz);
        let ang_local_r = root.rotation().inverse() * root.angvel();
        let ang_body_source =
            engine_to_source_vector([ang_local_r.x, ang_local_r.y, ang_local_r.z]);
        let qpos = self.joint_positions();
        let qvel = self.joint_velocities();
        let forces = self.foot_contact_forces_n();
        let contact_flags = [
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
        build_v3_proprio_frame(
            proj_grav,
            ang_body_source,
            &qpos,
            neutral,
            &qvel,
            previous_action,
            gait_clock,
            contact_flags,
        )
    }

    /// Summarizes lowest sole corner altitude and deepest active sole-terrain penetration.
    #[must_use]
    pub fn terrain_hit_summary(&self) -> TerrainHitSummary {
        let corners_source = [
            [-0.05218_f32, -0.044, -0.071],
            [-0.05218, 0.044, -0.071],
            [0.12382, -0.044, -0.071],
            [0.12382, 0.044, -0.071],
        ];
        let mut min_y = f32::INFINITY;
        for name in ["right_ankle_roll", "left_ankle_roll"] {
            if let Some(&handle) = self.body_handles.get(name) {
                let pose = self.world.bodies[handle].position();
                for corner in corners_source {
                    let local_r = Vector::new(corner[0], corner[2], -corner[1]);
                    let world_r = pose * local_r;
                    min_y = min_y.min(world_r.y);
                }
            }
        }

        let [right_sole, left_sole] = self.sole_colliders;
        let mut max_pen = 0.0_f32;
        let mut contact_points = 0_usize;
        for pair in self.world.contact_pairs() {
            let involves_sole = pair.collider1 == right_sole
                || pair.collider2 == right_sole
                || pair.collider1 == left_sole
                || pair.collider2 == left_sole;
            if !involves_sole || !pair.has_any_active_contact() {
                continue;
            }
            for manifold in &pair.manifolds {
                for contact in &manifold.points {
                    contact_points += 1;
                    if contact.dist < 0.0 {
                        max_pen = max_pen.max(-contact.dist);
                    }
                }
            }
        }

        TerrainHitSummary {
            min_sole_y_m: min_y,
            solver_max_penetration_m: max_pen,
            sole_contact_points: contact_points,
        }
    }
}

fn vec3_source_to_engine([x, y, z]: [f64; 3]) -> Vector {
    let arr = source_to_engine_vector([x as f32, y as f32, z as f32]);
    Vector::new(arr[0], arr[1], arr[2])
}

fn diff_vec_engine(child: [f64; 3], parent: [f64; 3]) -> Vector {
    vec3_source_to_engine([
        child[0] - parent[0],
        child[1] - parent[1],
        child[2] - parent[2],
    ])
}

fn build_mass_properties(
    spec: &GooseBodySpec,
    min_inertia: f32,
) -> Result<rapier3d::dynamics::MassProperties, SimulationError> {
    if !spec.mass_kg.is_finite() || spec.mass_kg <= 0.0 {
        return Err(SimulationError::InvalidParameter(
            "body mass_kg must be positive finite",
        ));
    }
    let com = vec3_source_to_engine(spec.com_local_m);
    let m = &spec.inertia_at_com_body_kg_m2;
    // Similarity transform I_engine = P * I_source * P^T for [x, y, z] -> [x, z, -y].
    let mut mat = [
        [m[0][0], m[0][2], -m[0][1]],
        [m[2][0], m[2][2], -m[2][1]],
        [-m[1][0], -m[1][2], m[1][1]],
    ];
    let (evals, q) = jacobi_3x3_symmetric(&mut mat);
    let floor = f64::from(min_inertia);
    let principal = Vector::new(
        evals[0].max(floor) as f32,
        evals[1].max(floor) as f32,
        evals[2].max(floor) as f32,
    );
    Ok(
        rapier3d::dynamics::MassProperties::with_principal_inertia_frame(
            com,
            spec.mass_kg as f32,
            principal,
            q,
        ),
    )
}

fn jacobi_3x3_symmetric(a: &mut [[f64; 3]; 3]) -> ([f64; 3], Rotation) {
    let mut q = Rotation::IDENTITY;
    let axes = [Vector::Z, Vector::Y, Vector::X];
    let pairs = [(0usize, 1usize, 0usize), (0, 2, 1), (1, 2, 2)];

    for _sweep in 0..24 {
        let mut max_off = 0.0_f64;
        for &(p, q_idx, _) in &pairs {
            max_off = max_off.max(a[p][q_idx].abs());
        }
        if max_off < 1.0e-15 {
            break;
        }
        for &(p, r, axis_idx) in &pairs {
            let apq = a[p][r];
            if apq.abs() < 1.0e-16 {
                continue;
            }
            let tau = (a[r][r] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let theta = s.atan2(c) as f32;

            let app = a[p][p] - t * apq;
            let arr = a[r][r] + t * apq;
            a[p][p] = app;
            a[r][r] = arr;
            a[p][r] = 0.0;
            a[r][p] = 0.0;

            for k in 0..3 {
                if k != p && k != r {
                    let akp = a[k][p];
                    let akr = a[k][r];
                    a[k][p] = c * akp - s * akr;
                    a[p][k] = a[k][p];
                    a[k][r] = s * akp + c * akr;
                    a[r][k] = a[k][r];
                }
            }

            // Columns of Givens update G: (0,1)->RotZ(-theta), (0,2)->RotY(+theta), (1,2)->RotX(-theta).
            let sign = if axis_idx == 1 { 1.0_f32 } else { -1.0_f32 };
            q = q * Rotation::from_axis_angle(axes[axis_idx], sign * theta);
        }
    }
    ([a[0][0], a[1][1], a[2][2]], q.normalize())
}

fn resolve_sole_shape(bundle: &GooseBundle, suffix: &str, mode: GooseSoleGeometry) -> SharedShape {
    if mode == GooseSoleGeometry::RoundedConvexHullOrBox {
        if let Some((rel, _)) = bundle
            .mesh_assets
            .iter()
            .find(|(k, _)| k.ends_with(suffix) && !k.contains("vis_"))
        {
            let obj_path = bundle.variant_dir.join(rel);
            if let Some(shape) = load_obj_convex_hull(&obj_path) {
                return shape;
            }
        }
    }
    // Exact sole box matching MuJoCo bounding extents: X 0.176 m, Z_m 0.01208 m, Y_m 0.088 m.
    SharedShape::compound(vec![(
        Pose::from_parts(Vector::new(0.03582, -0.06496, 0.0), Rotation::IDENTITY),
        SharedShape::cuboid(0.088, 0.00604, 0.044),
    )])
}

fn load_obj_convex_hull(path: &Path) -> Option<SharedShape> {
    let text = fs::read_to_string(path).ok()?;
    let mut pts = Vec::<Vector>::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("v") {
            continue;
        }
        let x: f32 = parts.next()?.parse().ok()?;
        let y: f32 = parts.next()?.parse().ok()?;
        let z: f32 = parts.next()?.parse().ok()?;
        let r = source_to_engine_vector([x, y, z]);
        pts.push(Vector::new(r[0], r[1], r[2]));
    }
    if pts.len() < 4 {
        return None;
    }
    SharedShape::convex_hull(&pts)
}

fn attach_protective_body_colliders(
    world: &mut PhysicsWorld,
    handles: &HashMap<String, RigidBodyHandle>,
    groups: InteractionGroups,
    friction: f32,
) {
    let boxes: [(&str, [f32; 3], [f32; 3]); 4] = [
        ("torso", [-0.049, 0.354, 0.0], [0.115, 0.140, 0.105]),
        ("head_roll", [0.075, 0.005, 0.0], [0.065, 0.045, 0.048]),
        (
            "right_knee_pitch",
            [0.011, -0.057, 0.015],
            [0.037, 0.105, 0.052],
        ),
        (
            "left_knee_pitch",
            [0.011, -0.057, -0.015],
            [0.037, 0.105, 0.052],
        ),
    ];
    for (body_name, center_r, half_r) in boxes {
        if let Some(&body) = handles.get(body_name) {
            let collider = ColliderBuilder::cuboid(half_r[0], half_r[1], half_r[2])
                .density(0.0)
                .translation(Vector::new(center_r[0], center_r[1], center_r[2]))
                .friction(friction)
                .restitution(0.0)
                .collision_groups(groups)
                .build();
            world
                .colliders
                .insert_with_parent(collider, body, &mut world.bodies);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_minigame::goose::{
        GooseVariant, V3_HEIGHT_SCAN_NX, V3_HEIGHT_SCAN_NY, default_handoff_bundle_root,
    };

    #[test]
    fn builds_goose_and_validates_inertia_plus_height_scan() {
        let Some(root) = default_handoff_bundle_root() else {
            return;
        };
        let bundle = GooseBundle::load_from_bundle_root(&root, GooseVariant::Light)
            .expect("bundle loads cleanly");
        let mut sim = GooseRapierWorld::from_bundle(&bundle, GooseWorldConfig::default())
            .expect("rapier world builds");
        sim.add_flat_ground(-0.001, 6.0, 0.65);
        // Add a 10 cm step ahead of the robot and an overhead beam directly above it.
        sim.add_floor_box([0.60, 0.0, 0.049], [0.25, 0.50, 0.050], 0.65);
        sim.add_overhang_beam([0.20, 0.0, 0.90], [0.40, 0.50, 0.04], 0.65);

        assert_eq!(sim.joints.len(), 18);
        assert_eq!(sim.body_handles.len(), 21);

        // Verify reconstructed mass & inertia tensor on torso match CAD MCI across all 9 entries.
        let torso = &sim.world.bodies[sim.torso_body];
        assert!(
            (torso.mass() - bundle.body("torso").unwrap().mass_kg as f32).abs() < 1.0e-5,
            "torso mass mutated by colliders: {}",
            torso.mass()
        );
        let total_mass: f32 = sim
            .body_handles
            .values()
            .map(|&h| sim.world.bodies[h].mass())
            .sum();
        assert!(
            (total_mass - bundle.total_mass_kg() as f32).abs() < 1.0e-4,
            "total robot mass mismatch: {total_mass} vs {}",
            bundle.total_mass_kg()
        );
        let recon = torso
            .mass_properties()
            .local_mprops
            .reconstruct_inertia_matrix()
            .to_cols_array();
        let src_i = bundle.body("torso").unwrap().inertia_at_com_body_kg_m2;
        let expected_engine = [
            [src_i[0][0], src_i[0][2], -src_i[0][1]],
            [src_i[2][0], src_i[2][2], -src_i[2][1]],
            [-src_i[1][0], -src_i[1][2], src_i[1][1]],
        ];
        for r in 0..3 {
            for c in 0..3 {
                assert!((recon[c * 3 + r] - expected_engine[r][c] as f32).abs() < 1.0e-5);
            }
        }

        for _ in 0..100 {
            sim.step_physics_100hz();
        }
        let summary = sim.terrain_hit_summary();
        let root_pos = sim.root_position_source_m();
        let root_rpy = sim.root_rpy_rad();
        let foot_forces = sim.foot_contact_forces_n();
        assert!(
            summary.sole_contact_points >= 2,
            "sole_contact_points < 2: summary={summary:?}, root_pos={root_pos:?}, root_rpy={root_rpy:?}, foot_forces={foot_forces:?}"
        );
        assert!(
            summary.solver_max_penetration_m < 0.008,
            "solver_max_penetration_m >= 0.008: summary={summary:?}, root_pos={root_pos:?}, root_rpy={root_rpy:?}, foot_forces={foot_forces:?}"
        );

        // Blind scan strictly zero.
        let blind = sim.query_height_scan_17x11(0.0);
        assert!(blind.iter().all(|&v| v == 0.0));

        // Active scan hits floor and stair (+0.099 m vs ~0.015 m root), ignoring 0.90 m overhang!
        let active = sim.query_height_scan_17x11(1.0);
        let root_z = sim.root_position_source_m()[2];
        // Sample (ix=4 -> x=0.0, iy=5 -> y=0.0) should hit ground z=-0.001 (never overhang +0.90).
        let center_idx = 4 * V3_HEIGHT_SCAN_NY + 5;
        assert!((active[center_idx] - (-0.001 - root_z)).abs() < 0.02);
        // Sample (ix=10 -> x=0.60, iy=5 -> y=0.0) should hit the 10 cm step top z=+0.099.
        let step_idx = 10 * V3_HEIGHT_SCAN_NY + 5;
        assert!((active[step_idx] - (0.099 - root_z)).abs() < 0.02);
        let _ = V3_HEIGHT_SCAN_NX;
    }

    #[test]
    fn initial_qpos_applies_to_multibody_coordinates_before_step() {
        let Some(root) = default_handoff_bundle_root() else {
            return;
        };
        let bundle = GooseBundle::load_from_bundle_root(&root, GooseVariant::Light)
            .expect("bundle loads cleanly");
        let mut q0 = [0.0_f32; V3_NUM_JOINTS];
        q0[9] = 0.30;
        q0[15] = -0.30;

        let mut cfg = GooseWorldConfig::default();
        cfg.gravity_engine = [0.0, 0.0, 0.0];
        cfg.fixed_root = true;
        cfg.root_offset_source_m = [0.0, 0.0, 2.0];
        cfg.initial_qpos = q0;
        cfg.initial_targets = q0;

        let mut sim = GooseRapierWorld::from_bundle(&bundle, cfg).expect("world builds cleanly");
        let q_init = sim.joint_positions();
        assert!(
            (q_init[9] - 0.30).abs() < 1.0e-4,
            "pre-step q[9]={} expected 0.30",
            q_init[9]
        );
        assert!(
            (q_init[15] - (-0.30)).abs() < 1.0e-4,
            "pre-step q[15]={} expected -0.30",
            q_init[15]
        );

        sim.step_physics_100hz();
        let q_after = sim.joint_positions();
        assert!(
            (q_after[9] - 0.30).abs() < 1.0e-4,
            "post-step q[9]={} expected 0.30",
            q_after[9]
        );
        assert!(
            (q_after[15] - (-0.30)).abs() < 1.0e-4,
            "post-step q[15]={} expected -0.30",
            q_after[15]
        );
    }
}
