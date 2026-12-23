//! Isolated 1:1 `unsafe extern "C"` FFI declarations for `native/jolt_bridge/sai_jolt.h`.

#![allow(non_camel_case_types, dead_code)]

pub const SAI_JOLT_ABI_VERSION: u32 = 1;
pub const SAI_JOLT_INVALID_BODY: u32 = 0xFFFF_FFFF;
pub const SAI_JOLT_INVALID_CONSTRAINT: u32 = 0xFFFF_FFFF;

pub const SAI_JOLT_MAX_ART_BODIES: usize = 64;
pub const SAI_JOLT_MAX_ART_JOINTS: usize = 32;
pub const SAI_JOLT_MAX_TORQUE_SPEED_PTS: usize = 8;
pub const SAI_JOLT_HEIGHT_SCAN_NX: usize = 17;
pub const SAI_JOLT_HEIGHT_SCAN_NY: usize = 11;
pub const SAI_JOLT_HEIGHT_SCAN_DIM: usize = 187;

pub const SAI_JOLT_LAYER_STATIC_FLOOR: u32 = 0;
pub const SAI_JOLT_LAYER_DYNAMIC_TERRAIN: u32 = 1;
pub const SAI_JOLT_LAYER_OVERHANG: u32 = 2;
pub const SAI_JOLT_LAYER_MACRO_VEHICLE: u32 = 3;
pub const SAI_JOLT_LAYER_ROBOT: u32 = 4;
pub const SAI_JOLT_LAYER_CARGO_PROP: u32 = 5;
pub const SAI_JOLT_LAYER_KINEMATIC_PROXY: u32 = 6;
pub const SAI_JOLT_LAYER_COUNT: u32 = 7;

pub const SAI_JOLT_MOTION_STATIC: u32 = 0;
pub const SAI_JOLT_MOTION_KINEMATIC: u32 = 1;
pub const SAI_JOLT_MOTION_DYNAMIC: u32 = 2;

pub const SAI_JOLT_MASS_CALCULATE_FROM_SHAPE: u32 = 0;
pub const SAI_JOLT_MASS_PROVIDE_MASS_ONLY: u32 = 1;
pub const SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA: u32 = 2;

pub const SAI_JOLT_PATCH_FLAG_P1_MOTOR_ARMATURE: u32 = 1 << 0;
pub const SAI_JOLT_PATCH_FLAG_P2_MANIFOLD_PREVIEW: u32 = 1 << 1;
pub const SAI_JOLT_PATCH_FLAG_P3_PER_CONTACT_SPRING: u32 = 1 << 2;
pub const SAI_JOLT_PATCH_FLAG_P4_MAX_NORMAL_IMPULSE: u32 = 1 << 3;
pub const SAI_JOLT_PATCH_FLAG_P5_HEIGHTFIELD_NON_POT: u32 = 1 << 4;
pub const SAI_JOLT_PATCH_FLAG_DOUBLE_PRECISION: u32 = 1 << 5;
pub const SAI_JOLT_PATCH_FLAG_P6_UNWRAPPED_LIMITED_HINGE: u32 = 1 << 6;
pub const SAI_JOLT_ALL_PATCH_FLAGS: u32 = 0x7F;

#[repr(C)]
pub struct SaiJoltWorld {
    _private: [u8; 0],
}

#[repr(C)]
pub struct SaiJoltShape {
    _private: [u8; 0],
}

#[repr(C)]
pub struct SaiJoltArticulation {
    _private: [u8; 0],
}

pub type SaiJoltBodyId = u32;
pub type SaiJoltConstraintId = u32;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SaiJoltBodyPose {
    pub pos: [f64; 3],
    pub rot: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SaiJoltSubShapeDesc {
    pub shape: *const SaiJoltShape,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SaiJoltHeightFieldDesc {
    pub samples: *const f32,
    pub sample_count: u32,
    pub offset: [f32; 3],
    pub scale: [f32; 3],
    pub min_height_value: f32,
    pub max_height_value: f32,
    pub block_size: u32,
    pub bits_per_sample: u32,
    pub active_edge_cos_angle: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SaiJoltWorldConfig {
    pub max_bodies: u32,
    pub max_body_pairs: u32,
    pub max_contact_constraints: u32,
    pub temp_allocator_bytes: u32,
    pub num_worker_threads: u32,
    pub gravity: [f32; 3],
    pub num_velocity_steps: u32,
    pub num_position_steps: u32,
    pub baumgarte: f32,
    pub penetration_slop: f32,
    pub speculative_contact_dist: f32,
    pub deterministic_simulation: u8,
    pub use_large_island_splitter: u8,
    pub allow_sleeping: u8,
    pub _pad0: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SaiJoltBodyDesc {
    pub shape: *const SaiJoltShape,
    pub pos: [f64; 3],
    pub rot: [f32; 4],
    pub motion_type: u32,
    pub object_layer: u32,
    pub mass_override_mode: u32,
    pub mass_kg: f32,
    pub com_local: [f32; 3],
    pub inertia_com_3x3: [f32; 9],
    pub min_principal_inertia: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub max_linear_velocity: f32,
    pub max_angular_velocity: f32,
    pub gravity_factor: f32,
    pub soil_footprint_area_m2: f32,
    pub collision_group_id: u32,
    pub allow_sleeping: u8,
    pub use_linear_cast_ccd: u8,
    pub num_velocity_steps_override: u8,
    pub num_position_steps_override: u8,
    pub user_data: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SaiJoltHingeDesc {
    pub body1: SaiJoltBodyId,
    pub body2: SaiJoltBodyId,
    pub pivot1: [f32; 3],
    pub pivot2: [f32; 3],
    pub axis1: [f32; 3],
    pub axis2: [f32; 3],
    pub limit_min: f32,
    pub limit_max: f32,
    pub kp: f32,
    pub kd: f32,
    pub armature: f32,
    pub max_torque: f32,
    pub max_friction_torque: f32,
    pub init_target_angle: f32,
    pub enable_position_motor: u8,
    pub num_velocity_steps_override: u8,
    pub num_position_steps_override: u8,
    pub _pad0: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SaiJoltPointConstraintDesc {
    pub body1: SaiJoltBodyId,
    pub body2: SaiJoltBodyId,
    pub anchor1: [f32; 3],
    pub anchor2: [f32; 3],
    pub num_velocity_steps_override: u8,
    pub num_position_steps_override: u8,
    pub _pad0: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SaiJoltArticulationBodyDesc {
    pub shape: *const SaiJoltShape,
    pub init_pos: [f64; 3],
    pub init_rot: [f32; 4],
    pub mass_kg: f32,
    pub com_local: [f32; 3],
    pub inertia_com_3x3: [f32; 9],
    pub friction: f32,
    pub restitution: f32,
    pub soil_footprint_area_m2: f32,
    pub is_fixed: u8,
    pub is_left_sole: u8,
    pub is_right_sole: u8,
    pub is_head_beak: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SaiJoltArticulationHingeDesc {
    pub parent_body_idx: u32,
    pub child_body_idx: u32,
    pub pivot_parent: [f32; 3],
    pub pivot_child: [f32; 3],
    pub axis_parent: [f32; 3],
    pub axis_child: [f32; 3],
    pub limit_min: f32,
    pub limit_max: f32,
    pub kp: f32,
    pub kd: f32,
    pub passive_damping: f32,
    pub frictionloss: f32,
    pub armature: f32,
    pub max_torque: f32,
    pub init_target: f32,
    pub is_driven: u8,
    pub num_velocity_steps_override: u8,
    pub num_position_steps_override: u8,
    pub use_explicit_stiffness: u8,
    pub torque_speed_count: u32,
    pub torque_speed_rad_s: [f32; SAI_JOLT_MAX_TORQUE_SPEED_PTS],
    pub torque_speed_nm: [f32; SAI_JOLT_MAX_TORQUE_SPEED_PTS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SaiJoltArticulationPointLoopDesc {
    pub body1_idx: u32,
    pub body2_idx: u32,
    pub anchor1: [f32; 3],
    pub anchor2: [f32; 3],
    pub num_velocity_steps_override: u8,
    pub num_position_steps_override: u8,
    pub _pad0: [u8; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SaiJoltArticulationDesc {
    pub bodies: *const SaiJoltArticulationBodyDesc,
    pub num_bodies: u32,
    pub hinges: *const SaiJoltArticulationHingeDesc,
    pub num_hinges: u32,
    pub point_loops: *const SaiJoltArticulationPointLoopDesc,
    pub num_point_loops: u32,
    pub root_body_idx: u32,
    pub collision_group_id: u32,
    pub min_principal_inertia: f32,
    pub velocity_ema_alpha: f32,
    pub max_positive_mech_power_w: f32,
    pub disable_self_collision: u8,
    pub _pad0: [u8; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SaiJoltArticulationState {
    pub root_pos: [f64; 3],
    pub root_rot: [f32; 4],
    pub root_linvel_world: [f32; 3],
    pub root_angvel_body: [f32; 3],
    pub root_angvel_raw_body: [f32; 3],
    pub qpos: [f32; SAI_JOLT_MAX_ART_JOINTS],
    pub qvel: [f32; SAI_JOLT_MAX_ART_JOINTS],
    pub qvel_raw: [f32; SAI_JOLT_MAX_ART_JOINTS],
    pub left_sole_force_n: f32,
    pub right_sole_force_n: f32,
    pub head_beak_force_n: f32,
    pub left_sole_contacts: u32,
    pub right_sole_contacts: u32,
    pub num_bodies: u32,
    pub num_driven_joints: u32,
    pub body_poses: [SaiJoltBodyPose; SAI_JOLT_MAX_ART_BODIES],
    pub body_ids: [SaiJoltBodyId; SAI_JOLT_MAX_ART_BODIES],
}

impl Default for SaiJoltArticulationState {
    fn default() -> Self {
        Self {
            root_pos: [0.0; 3],
            root_rot: [0.0, 0.0, 0.0, 1.0],
            root_linvel_world: [0.0; 3],
            root_angvel_body: [0.0; 3],
            root_angvel_raw_body: [0.0; 3],
            qpos: [0.0; SAI_JOLT_MAX_ART_JOINTS],
            qvel: [0.0; SAI_JOLT_MAX_ART_JOINTS],
            qvel_raw: [0.0; SAI_JOLT_MAX_ART_JOINTS],
            left_sole_force_n: 0.0,
            right_sole_force_n: 0.0,
            head_beak_force_n: 0.0,
            left_sole_contacts: 0,
            right_sole_contacts: 0,
            num_bodies: 0,
            num_driven_joints: 0,
            body_poses: [SaiJoltBodyPose::default(); SAI_JOLT_MAX_ART_BODIES],
            body_ids: [SAI_JOLT_INVALID_BODY; SAI_JOLT_MAX_ART_BODIES],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SaiJoltProxyImpulse {
    pub proxy_body_id: SaiJoltBodyId,
    pub linear_impulse: [f32; 3],
    pub angular_impulse: [f32; 3],
    pub total_normal_impulse: f32,
    pub contact_events: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SaiJoltRayHit {
    pub hit: u8,
    pub _pad0: [u8; 3],
    pub body_id: SaiJoltBodyId,
    pub object_layer: u32,
    pub fraction: f32,
    pub hit_pos: [f64; 3],
    pub hit_normal: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SaiJoltSoilGridDesc {
    pub terrain_body_id: SaiJoltBodyId,
    pub origin_x: f64,
    pub origin_z: f64,
    pub cell_size: f32,
    pub cells_x: u32,
    pub cells_z: u32,
    pub max_pressure_pa: *const f32,
    pub stiffness_pa_per_m: *const f32,
    pub damping_pa_s_per_m: *const f32,
    pub default_max_pressure_pa: f32,
    pub default_stiffness_pa_per_m: f32,
    pub default_damping_pa_s_per_m: f32,
    pub default_footprint_area_m2: f32,
}

unsafe extern "C" {
    pub fn sai_jolt_abi_version() -> u32;
    pub fn sai_jolt_patch_flags() -> u32;

    pub fn sai_jolt_shape_box_create(half_extents: *const f32, convex_radius: f32) -> *mut SaiJoltShape;
    pub fn sai_jolt_shape_sphere_create(radius: f32) -> *mut SaiJoltShape;
    pub fn sai_jolt_shape_capsule_create(half_height: f32, radius: f32) -> *mut SaiJoltShape;
    pub fn sai_jolt_shape_convex_hull_create(
        points_xyz: *const f32,
        num_points: u32,
        max_convex_radius: f32,
    ) -> *mut SaiJoltShape;
    pub fn sai_jolt_shape_mesh_create(
        vertices_xyz: *const f32,
        num_vertices: u32,
        indices: *const u32,
        num_indices: u32,
    ) -> *mut SaiJoltShape;
    pub fn sai_jolt_shape_compound_create(
        sub_shapes: *const SaiJoltSubShapeDesc,
        num_sub_shapes: u32,
    ) -> *mut SaiJoltShape;
    pub fn sai_jolt_shape_heightfield_create(desc: *const SaiJoltHeightFieldDesc) -> *mut SaiJoltShape;
    pub fn sai_jolt_shape_heightfield_set_heights(
        hf_shape: *mut SaiJoltShape,
        x: u32,
        y: u32,
        size_x: u32,
        size_y: u32,
        heights: *const f32,
        stride: i32,
    ) -> i32;
    pub fn sai_jolt_shape_heightfield_get_height_at(
        hf_shape: *const SaiJoltShape,
        local_x: f32,
        local_z: f32,
        out_y: *mut f32,
    ) -> i32;
    pub fn sai_jolt_shape_retain(shape: *mut SaiJoltShape);
    pub fn sai_jolt_shape_release(shape: *mut SaiJoltShape);

    pub fn sai_jolt_world_config_default(out_cfg: *mut SaiJoltWorldConfig);
    pub fn sai_jolt_world_create(cfg: *const SaiJoltWorldConfig) -> *mut SaiJoltWorld;
    pub fn sai_jolt_world_destroy(world: *mut SaiJoltWorld);
    pub fn sai_jolt_world_optimize_broadphase(world: *mut SaiJoltWorld);
    pub fn sai_jolt_world_step(world: *mut SaiJoltWorld, dt: f32, collision_steps: u32) -> i32;

    pub fn sai_jolt_body_desc_default(out_desc: *mut SaiJoltBodyDesc);
    pub fn sai_jolt_body_create(world: *mut SaiJoltWorld, desc: *const SaiJoltBodyDesc) -> SaiJoltBodyId;
    pub fn sai_jolt_body_destroy(world: *mut SaiJoltWorld, body_id: SaiJoltBodyId);
    pub fn sai_jolt_body_get_pose(
        world: *const SaiJoltWorld,
        body_id: SaiJoltBodyId,
        out_pos: *mut f64,
        out_rot: *mut f32,
    ) -> i32;
    pub fn sai_jolt_body_get_com_pose(
        world: *const SaiJoltWorld,
        body_id: SaiJoltBodyId,
        out_com_pos: *mut f64,
        out_rot: *mut f32,
    ) -> i32;
    pub fn sai_jolt_body_get_velocity(
        world: *const SaiJoltWorld,
        body_id: SaiJoltBodyId,
        out_linvel: *mut f32,
        out_angvel: *mut f32,
    ) -> i32;
    pub fn sai_jolt_body_set_pose(
        world: *mut SaiJoltWorld,
        body_id: SaiJoltBodyId,
        pos: *const f64,
        rot: *const f32,
        activate: u8,
    ) -> i32;
    pub fn sai_jolt_body_set_velocity(
        world: *mut SaiJoltWorld,
        body_id: SaiJoltBodyId,
        linvel: *const f32,
        angvel: *const f32,
    ) -> i32;
    pub fn sai_jolt_body_add_force(world: *mut SaiJoltWorld, body_id: SaiJoltBodyId, force: *const f32);
    pub fn sai_jolt_body_add_torque(world: *mut SaiJoltWorld, body_id: SaiJoltBodyId, torque: *const f32);
    pub fn sai_jolt_body_add_impulse(world: *mut SaiJoltWorld, body_id: SaiJoltBodyId, impulse: *const f32);
    pub fn sai_jolt_body_add_angular_impulse(
        world: *mut SaiJoltWorld,
        body_id: SaiJoltBodyId,
        ang_impulse: *const f32,
    );
    pub fn sai_jolt_body_move_kinematic(
        world: *mut SaiJoltWorld,
        body_id: SaiJoltBodyId,
        target_pos: *const f64,
        target_rot: *const f32,
        dt: f32,
    );
    pub fn sai_jolt_body_notify_shape_changed(
        world: *mut SaiJoltWorld,
        body_id: SaiJoltBodyId,
        update_mass_properties: u8,
        activate: u8,
    );
    pub fn sai_jolt_body_set_soil_footprint(world: *mut SaiJoltWorld, body_id: SaiJoltBodyId, area_m2: f32);

    pub fn sai_jolt_constraint_hinge_create(
        world: *mut SaiJoltWorld,
        desc: *const SaiJoltHingeDesc,
    ) -> SaiJoltConstraintId;
    pub fn sai_jolt_constraint_hinge_set_motor_target(
        world: *mut SaiJoltWorld,
        cid: SaiJoltConstraintId,
        target_angle: f32,
        target_vel: f32,
    ) -> i32;
    pub fn sai_jolt_constraint_hinge_get_angle(
        world: *const SaiJoltWorld,
        cid: SaiJoltConstraintId,
        out_angle: *mut f32,
    ) -> i32;
    pub fn sai_jolt_constraint_point_create(
        world: *mut SaiJoltWorld,
        desc: *const SaiJoltPointConstraintDesc,
    ) -> SaiJoltConstraintId;
    pub fn sai_jolt_constraint_fixed_create(
        world: *mut SaiJoltWorld,
        body1: SaiJoltBodyId,
        body2: SaiJoltBodyId,
    ) -> SaiJoltConstraintId;
    pub fn sai_jolt_constraint_destroy(world: *mut SaiJoltWorld, cid: SaiJoltConstraintId);

    pub fn sai_jolt_articulation_create(
        world: *mut SaiJoltWorld,
        desc: *const SaiJoltArticulationDesc,
    ) -> *mut SaiJoltArticulation;
    pub fn sai_jolt_articulation_destroy(world: *mut SaiJoltWorld, art: *mut SaiJoltArticulation);
    pub fn sai_jolt_articulation_set_joint_targets(
        art: *mut SaiJoltArticulation,
        targets: *const f32,
        count: u32,
    ) -> i32;
    pub fn sai_jolt_articulation_set_joint_targets_with_torque_scale(
        art: *mut SaiJoltArticulation,
        targets: *const f32,
        count: u32,
        torque_scale: f32,
    ) -> i32;
    pub fn sai_jolt_articulation_read_state(
        art: *const SaiJoltArticulation,
        out_state: *mut SaiJoltArticulationState,
    ) -> i32;
    pub fn sai_jolt_articulation_disable_self_pair(
        art: *mut SaiJoltArticulation,
        body_idx_a: u32,
        body_idx_b: u32,
    ) -> i32;

    pub fn sai_jolt_proxy_create(
        micro_world: *mut SaiJoltWorld,
        shared_shape: *const SaiJoltShape,
        init_pos: *const f64,
        init_rot: *const f32,
        friction: f32,
        restitution: f32,
    ) -> SaiJoltBodyId;
    pub fn sai_jolt_world_step_nested(
        micro_world: *mut SaiJoltWorld,
        proxy_ids: *const SaiJoltBodyId,
        t0_poses: *const SaiJoltBodyPose,
        t1_poses: *const SaiJoltBodyPose,
        num_proxies: u32,
        substeps: u32,
        dt_macro: f32,
        out_proxy_impulses: *mut SaiJoltProxyImpulse,
    ) -> i32;

    pub fn sai_jolt_cast_height_scan_17x11(
        world: *const SaiJoltWorld,
        root_pos_engine: *const f64,
        yaw_rad: f32,
        ray_start_above_root_m: f32,
        ray_length_m: f32,
        min_rel_h: f32,
        max_rel_h: f32,
        out_heights_187: *mut f32,
    ) -> i32;
    pub fn sai_jolt_cast_ray(
        world: *const SaiJoltWorld,
        origin: *const f64,
        dir_len: *const f32,
        layer_mask: u32,
        out_hit: *mut SaiJoltRayHit,
    ) -> i32;

    pub fn sai_jolt_world_set_soil_grid(
        world: *mut SaiJoltWorld,
        desc: *const SaiJoltSoilGridDesc,
    ) -> i32;
    pub fn sai_jolt_world_clear_soil_grid(world: *mut SaiJoltWorld);
}
