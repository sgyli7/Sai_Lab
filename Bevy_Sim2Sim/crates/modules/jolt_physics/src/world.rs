//! Safe RAII wrappers around `SaiJoltShape*` and `SaiJoltWorld*` (zero global singletons).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard};

use serde::{Deserialize, Serialize};

use crate::error::JoltError;
use crate::ffi;

/// Strict 7-layer Jolt collision partitioning matching `SaiJoltObjectLayer`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JoltObjectLayer {
    StaticFloor = ffi::SAI_JOLT_LAYER_STATIC_FLOOR,
    DynamicTerrain = ffi::SAI_JOLT_LAYER_DYNAMIC_TERRAIN,
    Overhang = ffi::SAI_JOLT_LAYER_OVERHANG,
    MacroVehicle = ffi::SAI_JOLT_LAYER_MACRO_VEHICLE,
    Robot = ffi::SAI_JOLT_LAYER_ROBOT,
    CargoProp = ffi::SAI_JOLT_LAYER_CARGO_PROP,
    KinematicProxy = ffi::SAI_JOLT_LAYER_KINEMATIC_PROXY,
}

impl JoltObjectLayer {
    /// Bitmask bit `(1 << layer)` for `cast_ray`.
    #[must_use]
    pub const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    /// Converts a raw layer integer back into [`JoltObjectLayer`] if valid.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            ffi::SAI_JOLT_LAYER_STATIC_FLOOR => Some(Self::StaticFloor),
            ffi::SAI_JOLT_LAYER_DYNAMIC_TERRAIN => Some(Self::DynamicTerrain),
            ffi::SAI_JOLT_LAYER_OVERHANG => Some(Self::Overhang),
            ffi::SAI_JOLT_LAYER_MACRO_VEHICLE => Some(Self::MacroVehicle),
            ffi::SAI_JOLT_LAYER_ROBOT => Some(Self::Robot),
            ffi::SAI_JOLT_LAYER_CARGO_PROP => Some(Self::CargoProp),
            ffi::SAI_JOLT_LAYER_KINEMATIC_PROXY => Some(Self::KinematicProxy),
            _ => None,
        }
    }
}

/// Jolt rigid-body motion type matching `SaiJoltMotionType`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoltMotionType {
    Static = ffi::SAI_JOLT_MOTION_STATIC,
    Kinematic = ffi::SAI_JOLT_MOTION_KINEMATIC,
    Dynamic = ffi::SAI_JOLT_MOTION_DYNAMIC,
}

/// Mass & inertia override policy matching `SaiJoltMassOverrideMode`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JoltMassOverride {
    /// Compute mass and inertia from shape volume * density.
    CalculateFromShape,
    /// Override mass (kg) and scale shape inertia tensor accordingly.
    ProvideMass { mass_kg: f32 },
    /// Provide exact mass (kg), local CoM offset (m), and full symmetric 3x3 inertia at CoM (kg*m^2).
    ProvideMassAndInertia {
        mass_kg: f32,
        com_local: [f32; 3],
        inertia_com_3x3: [f32; 9],
        min_principal_inertia: f32,
    },
}

/// Double-precision world body pose (`pos` in m, `rot` unit quaternion `[x, y, z, w]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JoltBodyPose {
    pub pos: [f64; 3],
    pub rot: [f32; 4],
}

impl Default for JoltBodyPose {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            rot: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl JoltBodyPose {
    pub(crate) fn to_ffi(self) -> ffi::SaiJoltBodyPose {
        ffi::SaiJoltBodyPose {
            pos: self.pos,
            rot: self.rot,
        }
    }

    pub(crate) fn from_ffi(p: ffi::SaiJoltBodyPose) -> Self {
        Self {
            pos: p.pos,
            rot: p.rot,
        }
    }
}

/// Rigid body identifier scoped to one [`JoltWorld`].
pub type JoltBodyId = ffi::SaiJoltBodyId;

/// Constraint identifier scoped to one [`JoltWorld`].
pub type JoltConstraintId = ffi::SaiJoltConstraintId;

/// Verifies `sai_jolt.dll` ABI version (`== 1`) and returns patch bitmask (`0x3F` when P1–P5 + f64 ON).
pub fn check_jolt_abi() -> Result<u32, JoltError> {
    let ver = unsafe { ffi::sai_jolt_abi_version() };
    if ver != ffi::SAI_JOLT_ABI_VERSION {
        return Err(JoltError::AbiMismatch {
            got: ver,
            expected: ffi::SAI_JOLT_ABI_VERSION,
        });
    }
    Ok(unsafe { ffi::sai_jolt_patch_flags() })
}

/// Ref-counted Jolt collision shape (`RefConst<Shape>`), safe to share zero-copy across
/// `World_Macro` and `World_Micro`. Dynamic `HeightFieldShape` instances carry a shared `RwLock`
/// so in-place `SetHeights` mutations can never race with concurrent world stepping or raycasts.
pub struct JoltShape {
    raw: *mut ffi::SaiJoltShape,
    hf_rwlock: Option<Arc<RwLock<()>>>,
}

unsafe impl Send for JoltShape {}
unsafe impl Sync for JoltShape {}

impl Clone for JoltShape {
    fn clone(&self) -> Self {
        unsafe {
            ffi::sai_jolt_shape_retain(self.raw);
        }
        Self {
            raw: self.raw,
            hf_rwlock: self.hf_rwlock.clone(),
        }
    }
}

impl Drop for JoltShape {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::sai_jolt_shape_release(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Sub-shape entry used to compose compound collision shapes.
#[derive(Clone)]
pub struct JoltSubShape {
    pub shape: JoltShape,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
}

impl JoltSubShape {
    #[must_use]
    pub fn with_offset(shape: JoltShape, pos: [f32; 3]) -> Self {
        Self {
            shape,
            pos,
            rot: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Parameters creating a dynamic `HeightFieldShape` (supports arbitrary non-PoT multiples of `block_size` via P5).
#[derive(Debug, Clone)]
pub struct JoltHeightFieldConfig {
    pub samples: Vec<f32>,
    pub sample_count: u32,
    pub offset: [f32; 3],
    pub scale: [f32; 3],
    pub min_height_value: f32,
    pub max_height_value: f32,
    pub block_size: u32,
    pub bits_per_sample: u32,
    pub active_edge_cos_angle: f32,
}

impl Default for JoltHeightFieldConfig {
    fn default() -> Self {
        Self {
            samples: Vec::new(),
            sample_count: 0,
            offset: [0.0; 3],
            scale: [1.0, 1.0, 1.0],
            min_height_value: -5.0,
            max_height_value: 20.0,
            block_size: 4,
            bits_per_sample: 16,
            active_edge_cos_angle: 0.996_195,
        }
    }
}

impl JoltShape {
    pub(crate) fn as_ptr(&self) -> *const ffi::SaiJoltShape {
        self.raw
    }

    /// Creates a box shape with half-extents `[hx, hy, hz]` (m).
    pub fn new_box(half_extents: [f32; 3], convex_radius: f32) -> Result<Self, JoltError> {
        let raw = unsafe { ffi::sai_jolt_shape_box_create(half_extents.as_ptr(), convex_radius) };
        Self::from_raw(raw, "box shape")
    }

    /// Creates a sphere shape of `radius` (m).
    pub fn new_sphere(radius: f32) -> Result<Self, JoltError> {
        let raw = unsafe { ffi::sai_jolt_shape_sphere_create(radius) };
        Self::from_raw(raw, "sphere shape")
    }

    /// Creates a capsule shape aligned with `+Y` (`half_height`, `radius` in m).
    pub fn new_capsule(half_height: f32, radius: f32) -> Result<Self, JoltError> {
        let raw = unsafe { ffi::sai_jolt_shape_capsule_create(half_height, radius) };
        Self::from_raw(raw, "capsule shape")
    }

    /// Creates a convex hull shape from flat `[x, y, z]` vertices in engine Y-up coordinates.
    pub fn new_convex_hull(points_xyz: &[f32], max_convex_radius: f32) -> Result<Self, JoltError> {
        if points_xyz.len() < 12 || !points_xyz.len().is_multiple_of(3) {
            return Err(JoltError::InvalidArgument(format!(
                "convex hull expects multiple of 3 floats (>= 12), got {}",
                points_xyz.len()
            )));
        }
        let num_points = (points_xyz.len() / 3) as u32;
        let raw = unsafe {
            ffi::sai_jolt_shape_convex_hull_create(
                points_xyz.as_ptr(),
                num_points,
                max_convex_radius,
            )
        };
        Self::from_raw(raw, "convex hull shape")
    }

    /// Creates a static triangle mesh shape from vertices and triangle indices.
    pub fn new_mesh(vertices_xyz: &[f32], indices: &[u32]) -> Result<Self, JoltError> {
        if vertices_xyz.len() < 9 || !vertices_xyz.len().is_multiple_of(3) {
            return Err(JoltError::InvalidArgument(format!(
                "mesh vertices must be multiple of 3 floats (>= 9), got {}",
                vertices_xyz.len()
            )));
        }
        if indices.len() < 3 || !indices.len().is_multiple_of(3) {
            return Err(JoltError::InvalidArgument(format!(
                "mesh indices must be multiple of 3 (>= 3), got {}",
                indices.len()
            )));
        }
        let raw = unsafe {
            ffi::sai_jolt_shape_mesh_create(
                vertices_xyz.as_ptr(),
                (vertices_xyz.len() / 3) as u32,
                indices.as_ptr(),
                indices.len() as u32,
            )
        };
        Self::from_raw(raw, "triangle mesh shape")
    }

    /// Creates a compound shape aggregating positioned/rotated child sub-shapes.
    pub fn new_compound(sub_shapes: &[JoltSubShape]) -> Result<Self, JoltError> {
        if sub_shapes.is_empty() {
            return Err(JoltError::InvalidArgument(
                "compound shape requires at least 1 sub-shape".into(),
            ));
        }
        let descs: Vec<ffi::SaiJoltSubShapeDesc> = sub_shapes
            .iter()
            .map(|s| ffi::SaiJoltSubShapeDesc {
                shape: s.shape.as_ptr(),
                pos: s.pos,
                rot: s.rot,
            })
            .collect();
        let raw =
            unsafe { ffi::sai_jolt_shape_compound_create(descs.as_ptr(), descs.len() as u32) };
        Self::from_raw(raw, "compound shape")
    }

    /// Creates a mutable `HeightFieldShape` supporting local dirty-block updates via P5.
    pub fn new_heightfield(cfg: &JoltHeightFieldConfig) -> Result<Self, JoltError> {
        let expected = (cfg.sample_count as usize) * (cfg.sample_count as usize);
        if cfg.sample_count == 0 || cfg.samples.len() != expected {
            return Err(JoltError::InvalidArgument(format!(
                "heightfield expected {expected} samples ({}x{}), got {}",
                cfg.sample_count,
                cfg.sample_count,
                cfg.samples.len()
            )));
        }
        let desc = ffi::SaiJoltHeightFieldDesc {
            samples: cfg.samples.as_ptr(),
            sample_count: cfg.sample_count,
            offset: cfg.offset,
            scale: cfg.scale,
            min_height_value: cfg.min_height_value,
            max_height_value: cfg.max_height_value,
            block_size: cfg.block_size,
            bits_per_sample: cfg.bits_per_sample,
            active_edge_cos_angle: cfg.active_edge_cos_angle,
        };
        let raw = unsafe { ffi::sai_jolt_shape_heightfield_create(&desc) };
        if raw.is_null() {
            Err(JoltError::NullHandle("heightfield shape"))
        } else {
            Ok(Self {
                raw,
                hf_rwlock: Some(Arc::new(RwLock::new(()))),
            })
        }
    }

    /// Updates a local dirty-block patch on a `HeightFieldShape` (multiples of `block_size`).
    ///
    /// Validates `stride >= size_x` and `heights.len() >= (size_y - 1) * stride + size_x`, and
    /// acquires the heightfield write lock so cloned handles in any `JoltWorld` cannot race.
    pub fn heightfield_set_heights(
        &mut self,
        x: u32,
        y: u32,
        size_x: u32,
        size_y: u32,
        heights: &[f32],
        stride: i32,
    ) -> Result<(), JoltError> {
        if size_x == 0 || size_y == 0 {
            return Err(JoltError::InvalidArgument(format!(
                "heightfield_set_heights requires non-zero patch size ({size_x}x{size_y})"
            )));
        }
        let min_stride = i32::try_from(size_x).map_err(|_| {
            JoltError::InvalidArgument(format!("heightfield_set_heights size_x overflow: {size_x}"))
        })?;
        if stride < min_stride {
            return Err(JoltError::InvalidArgument(format!(
                "heightfield_set_heights stride ({stride}) < size_x ({size_x})"
            )));
        }
        let stride_usize = stride as usize;
        let required = (size_y as usize - 1)
            .checked_mul(stride_usize)
            .and_then(|v| v.checked_add(size_x as usize))
            .ok_or_else(|| {
                JoltError::InvalidArgument("heightfield_set_heights index overflow".into())
            })?;
        if heights.len() < required {
            return Err(JoltError::InvalidArgument(format!(
                "heightfield_set_heights slice len {} < required {required} ({size_x}x{size_y}, stride={stride})",
                heights.len()
            )));
        }
        let _write_guard = self
            .hf_rwlock
            .as_ref()
            .map(|l| l.write().expect("JoltShape heightfield RwLock poisoned"));
        let rc = unsafe {
            ffi::sai_jolt_shape_heightfield_set_heights(
                self.raw,
                x,
                y,
                size_x,
                size_y,
                heights.as_ptr(),
                stride,
            )
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_shape_heightfield_set_heights",
                code: rc,
            });
        }
        Ok(())
    }

    /// Samples local surface height on a `HeightFieldShape` (`None` if out of bounds or hole).
    #[must_use]
    pub fn heightfield_get_height_at(&self, local_x: f32, local_z: f32) -> Option<f32> {
        let _read_guard = self
            .hf_rwlock
            .as_ref()
            .map(|l| l.read().expect("JoltShape heightfield RwLock poisoned"));
        let mut out_y = 0.0_f32;
        let hit = unsafe {
            ffi::sai_jolt_shape_heightfield_get_height_at(self.raw, local_x, local_z, &mut out_y)
        };
        if hit == 1 { Some(out_y) } else { None }
    }

    fn from_raw(raw: *mut ffi::SaiJoltShape, label: &'static str) -> Result<Self, JoltError> {
        if raw.is_null() {
            Err(JoltError::NullHandle(label))
        } else {
            Ok(Self {
                raw,
                hf_rwlock: None,
            })
        }
    }
}

/// Configuration for creating an independent [`JoltWorld`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JoltWorldConfig {
    pub max_bodies: u32,
    pub max_body_pairs: u32,
    pub max_contact_constraints: u32,
    pub temp_allocator_bytes: u32,
    /// `0` = inline single-thread (lowest latency for `World_Micro`), `> 0` = multi-threaded pool.
    pub num_worker_threads: u32,
    pub gravity: [f32; 3],
    pub num_velocity_steps: u32,
    pub num_position_steps: u32,
    pub baumgarte: f32,
    pub penetration_slop: f32,
    pub speculative_contact_dist: f32,
    pub deterministic_simulation: bool,
    pub use_large_island_splitter: bool,
    pub allow_sleeping: bool,
}

impl Default for JoltWorldConfig {
    fn default() -> Self {
        let mut raw = ffi::SaiJoltWorldConfig::default();
        unsafe {
            ffi::sai_jolt_world_config_default(&mut raw);
        }
        Self {
            max_bodies: raw.max_bodies,
            max_body_pairs: raw.max_body_pairs,
            max_contact_constraints: raw.max_contact_constraints,
            temp_allocator_bytes: raw.temp_allocator_bytes,
            num_worker_threads: raw.num_worker_threads,
            gravity: raw.gravity,
            num_velocity_steps: raw.num_velocity_steps,
            num_position_steps: raw.num_position_steps,
            baumgarte: raw.baumgarte,
            penetration_slop: raw.penetration_slop,
            speculative_contact_dist: raw.speculative_contact_dist,
            deterministic_simulation: raw.deterministic_simulation != 0,
            use_large_island_splitter: raw.use_large_island_splitter != 0,
            allow_sleeping: raw.allow_sleeping != 0,
        }
    }
}

impl JoltWorldConfig {
    fn to_ffi(self) -> ffi::SaiJoltWorldConfig {
        ffi::SaiJoltWorldConfig {
            max_bodies: self.max_bodies,
            max_body_pairs: self.max_body_pairs,
            max_contact_constraints: self.max_contact_constraints,
            temp_allocator_bytes: self.temp_allocator_bytes,
            num_worker_threads: self.num_worker_threads,
            gravity: self.gravity,
            num_velocity_steps: self.num_velocity_steps,
            num_position_steps: self.num_position_steps,
            baumgarte: self.baumgarte,
            penetration_slop: self.penetration_slop,
            speculative_contact_dist: self.speculative_contact_dist,
            deterministic_simulation: u8::from(self.deterministic_simulation),
            use_large_island_splitter: u8::from(self.use_large_island_splitter),
            allow_sleeping: u8::from(self.allow_sleeping),
            _pad0: 0,
        }
    }
}

/// Safe descriptor for adding a rigid body to a [`JoltWorld`].
#[derive(Clone)]
pub struct JoltBodyDesc {
    pub shape: Option<JoltShape>,
    pub pos: [f64; 3],
    pub rot: [f32; 4],
    pub motion_type: JoltMotionType,
    pub object_layer: JoltObjectLayer,
    pub mass_override: JoltMassOverride,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub max_linear_velocity: f32,
    pub max_angular_velocity: f32,
    pub gravity_factor: f32,
    pub soil_footprint_area_m2: f32,
    pub collision_group_id: u32,
    pub allow_sleeping: bool,
    pub use_linear_cast_ccd: bool,
    pub num_velocity_steps_override: u8,
    pub num_position_steps_override: u8,
    pub user_data: u64,
}

impl Default for JoltBodyDesc {
    fn default() -> Self {
        Self {
            shape: None,
            pos: [0.0; 3],
            rot: [0.0, 0.0, 0.0, 1.0],
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::CargoProp,
            mass_override: JoltMassOverride::CalculateFromShape,
            friction: 0.65,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            max_linear_velocity: 500.0,
            max_angular_velocity: 47.12,
            gravity_factor: 1.0,
            soil_footprint_area_m2: 0.0,
            collision_group_id: 0,
            allow_sleeping: true,
            use_linear_cast_ccd: false,
            num_velocity_steps_override: 0,
            num_position_steps_override: 0,
            user_data: 0,
        }
    }
}

/// Safe descriptor for a general hinge constraint (with optional P1 `armature`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JoltHingeDesc {
    pub body1: JoltBodyId,
    pub body2: JoltBodyId,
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
    pub enable_position_motor: bool,
    pub num_velocity_steps_override: u8,
    pub num_position_steps_override: u8,
}

impl Default for JoltHingeDesc {
    fn default() -> Self {
        Self {
            body1: ffi::SAI_JOLT_INVALID_BODY,
            body2: ffi::SAI_JOLT_INVALID_BODY,
            pivot1: [0.0; 3],
            pivot2: [0.0; 3],
            axis1: [0.0, 1.0, 0.0],
            axis2: [0.0, 1.0, 0.0],
            limit_min: -std::f32::consts::PI,
            limit_max: std::f32::consts::PI,
            kp: 0.0,
            kd: 0.0,
            armature: 0.0,
            max_torque: 0.0,
            max_friction_torque: 0.0,
            init_target_angle: 0.0,
            enable_position_motor: false,
            num_velocity_steps_override: 0,
            num_position_steps_override: 0,
        }
    }
}

/// Accumulated impulses exerted ON a kinematic proxy during `step_nested`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct JoltProxyImpulse {
    pub proxy_body_id: JoltBodyId,
    pub linear_impulse: [f32; 3],
    pub angular_impulse: [f32; 3],
    pub total_normal_impulse: f32,
    pub contact_events: u32,
}

/// Result returned by [`JoltWorld::cast_ray`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct JoltRayHit {
    pub hit: bool,
    pub body_id: JoltBodyId,
    pub object_layer: Option<JoltObjectLayer>,
    pub fraction: f32,
    pub hit_pos: [f64; 3],
    pub hit_normal: [f32; 3],
}

/// Owning soil bearing grid configuration activating Jolt patches P2–P4.
#[derive(Debug, Clone, PartialEq)]
pub struct JoltSoilGridConfig {
    /// `None` applies bearing laws to all `DynamicTerrain` bodies.
    pub terrain_body_id: Option<JoltBodyId>,
    pub origin_x: f64,
    pub origin_z: f64,
    pub cell_size: f32,
    pub cells_x: u32,
    pub cells_z: u32,
    pub max_pressure_pa: Option<Vec<f32>>,
    pub stiffness_pa_per_m: Option<Vec<f32>>,
    pub damping_pa_s_per_m: Option<Vec<f32>>,
    pub default_max_pressure_pa: f32,
    pub default_stiffness_pa_per_m: f32,
    pub default_damping_pa_s_per_m: f32,
    pub default_footprint_area_m2: f32,
}

impl Default for JoltSoilGridConfig {
    fn default() -> Self {
        Self {
            terrain_body_id: None,
            origin_x: 0.0,
            origin_z: 0.0,
            cell_size: 0.125,
            cells_x: 0,
            cells_z: 0,
            max_pressure_pa: None,
            stiffness_pa_per_m: None,
            damping_pa_s_per_m: None,
            default_max_pressure_pa: f32::MAX,
            default_stiffness_pa_per_m: 0.0,
            default_damping_pa_s_per_m: 0.0,
            default_footprint_area_m2: 0.0,
        }
    }
}

pub(crate) struct JoltWorldHandle {
    pub(crate) raw: *mut ffi::SaiJoltWorld,
}

unsafe impl Send for JoltWorldHandle {}

impl Drop for JoltWorldHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::sai_jolt_world_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Independent Jolt 5.6.0 physics world (zero global singletons; guaranteed drop ordering via `Arc<Mutex<_>>`).
pub struct JoltWorld {
    inner: Arc<Mutex<JoltWorldHandle>>,
    retained_shapes: BTreeMap<JoltBodyId, JoltShape>,
    heightfield_locks: BTreeMap<JoltBodyId, Arc<RwLock<()>>>,
}

impl JoltWorld {
    /// Creates a new isolated Jolt world after verifying `sai_jolt_abi_version() == 1`.
    pub fn new(config: JoltWorldConfig) -> Result<Self, JoltError> {
        let _flags = check_jolt_abi()?;
        let ffi_cfg = config.to_ffi();
        let raw = unsafe { ffi::sai_jolt_world_create(&ffi_cfg) };
        if raw.is_null() {
            return Err(JoltError::NullHandle("SaiJoltWorld"));
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(JoltWorldHandle { raw })),
            retained_shapes: BTreeMap::new(),
            heightfield_locks: BTreeMap::new(),
        })
    }

    /// Acquires shared read locks (in canonical pointer order) on all heightfield shapes attached
    /// to this world so concurrent `JoltShape::heightfield_set_heights` calls can never data-race.
    fn lock_heightfields_read(&self) -> Vec<RwLockReadGuard<'_, ()>> {
        if self.heightfield_locks.is_empty() {
            return Vec::new();
        }
        let mut ptrs: Vec<&Arc<RwLock<()>>> = self.heightfield_locks.values().collect();
        ptrs.sort_by_key(|a| Arc::as_ptr(*a) as usize);
        ptrs.dedup_by_key(|a| Arc::as_ptr(*a) as usize);
        ptrs.into_iter()
            .map(|l| l.read().expect("JoltShape heightfield RwLock poisoned"))
            .collect()
    }

    pub(crate) fn inner_arc(&self) -> Arc<Mutex<JoltWorldHandle>> {
        Arc::clone(&self.inner)
    }

    pub(crate) fn lock_handle(&self) -> MutexGuard<'_, JoltWorldHandle> {
        self.inner.lock().expect("JoltWorld mutex poisoned")
    }

    /// Rebuilds broadphase BVH after bulk static terrain/scene spawns.
    pub fn optimize_broadphase(&mut self) {
        let _hf_guards = self.lock_heightfields_read();
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_world_optimize_broadphase(guard.raw);
        }
    }

    /// Advances the world by `dt` seconds across `collision_steps` substeps.
    pub fn step(&mut self, dt: f32, collision_steps: u32) -> Result<(), JoltError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(JoltError::InvalidArgument(format!("step dt={dt}")));
        }
        let _hf_guards = self.lock_heightfields_read();
        let guard = self.lock_handle();
        let rc = unsafe { ffi::sai_jolt_world_step(guard.raw, dt, collision_steps.max(1)) };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_world_step",
                code: rc,
            });
        }
        Ok(())
    }

    /// Creates a rigid body from `desc` and returns its world-scoped [`JoltBodyId`].
    pub fn create_body(&mut self, desc: &JoltBodyDesc) -> Result<JoltBodyId, JoltError> {
        let mut raw = ffi::SaiJoltBodyDesc {
            shape: std::ptr::null(),
            pos: [0.0; 3],
            rot: [0.0, 0.0, 0.0, 1.0],
            motion_type: 0,
            object_layer: 0,
            mass_override_mode: 0,
            mass_kg: 1.0,
            com_local: [0.0; 3],
            inertia_com_3x3: [0.0; 9],
            min_principal_inertia: 1.0e-6,
            friction: 0.65,
            restitution: 0.0,
            linear_damping: 0.0,
            angular_damping: 0.0,
            max_linear_velocity: 500.0,
            max_angular_velocity: 47.12,
            gravity_factor: 1.0,
            soil_footprint_area_m2: 0.0,
            collision_group_id: 0,
            allow_sleeping: 1,
            use_linear_cast_ccd: 0,
            num_velocity_steps_override: 0,
            num_position_steps_override: 0,
            user_data: 0,
        };
        unsafe {
            ffi::sai_jolt_body_desc_default(&mut raw);
        }
        if let Some(s) = &desc.shape {
            raw.shape = s.as_ptr();
        }
        raw.pos = desc.pos;
        raw.rot = desc.rot;
        raw.motion_type = desc.motion_type as u32;
        raw.object_layer = desc.object_layer as u32;
        match desc.mass_override {
            JoltMassOverride::CalculateFromShape => {
                raw.mass_override_mode = ffi::SAI_JOLT_MASS_CALCULATE_FROM_SHAPE;
            }
            JoltMassOverride::ProvideMass { mass_kg } => {
                raw.mass_override_mode = ffi::SAI_JOLT_MASS_PROVIDE_MASS_ONLY;
                raw.mass_kg = mass_kg;
            }
            JoltMassOverride::ProvideMassAndInertia {
                mass_kg,
                com_local,
                inertia_com_3x3,
                min_principal_inertia,
            } => {
                raw.mass_override_mode = ffi::SAI_JOLT_MASS_PROVIDE_MASS_AND_INERTIA;
                raw.mass_kg = mass_kg;
                raw.com_local = com_local;
                raw.inertia_com_3x3 = inertia_com_3x3;
                raw.min_principal_inertia = min_principal_inertia;
            }
        }
        raw.friction = desc.friction;
        raw.restitution = desc.restitution;
        raw.linear_damping = desc.linear_damping;
        raw.angular_damping = desc.angular_damping;
        raw.max_linear_velocity = desc.max_linear_velocity;
        raw.max_angular_velocity = desc.max_angular_velocity;
        raw.gravity_factor = desc.gravity_factor;
        raw.soil_footprint_area_m2 = desc.soil_footprint_area_m2;
        raw.collision_group_id = desc.collision_group_id;
        raw.allow_sleeping = u8::from(desc.allow_sleeping);
        raw.use_linear_cast_ccd = u8::from(desc.use_linear_cast_ccd);
        raw.num_velocity_steps_override = desc.num_velocity_steps_override;
        raw.num_position_steps_override = desc.num_position_steps_override;
        raw.user_data = desc.user_data;

        let id = {
            let guard = self.lock_handle();
            unsafe { ffi::sai_jolt_body_create(guard.raw, &raw) }
        };
        if id == ffi::SAI_JOLT_INVALID_BODY {
            return Err(JoltError::InvalidArgument("sai_jolt_body_create returned INVALID_BODY".into()));
        }
        if let Some(s) = &desc.shape {
            if let Some(l) = &s.hf_rwlock {
                self.heightfield_locks.insert(id, Arc::clone(l));
            }
            self.retained_shapes.insert(id, s.clone());
        }
        Ok(id)
    }

    /// Removes and destroys a rigid body.
    pub fn destroy_body(&mut self, body_id: JoltBodyId) {
        {
            let guard = self.lock_handle();
            unsafe {
                ffi::sai_jolt_body_destroy(guard.raw, body_id);
            }
        }
        self.retained_shapes.remove(&body_id);
        self.heightfield_locks.remove(&body_id);
    }

    /// Reads body world origin pose (`pos` in m, `rot` `[x, y, z, w]`).
    pub fn body_pose(&self, body_id: JoltBodyId) -> Result<JoltBodyPose, JoltError> {
        let mut pos = [0.0_f64; 3];
        let mut rot = [0.0_f32; 4];
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_body_get_pose(guard.raw, body_id, pos.as_mut_ptr(), rot.as_mut_ptr())
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_body_get_pose",
                code: rc,
            });
        }
        Ok(JoltBodyPose { pos, rot })
    }

    /// Reads body world center-of-mass pose (`pos` in m, `rot` `[x, y, z, w]`).
    pub fn body_com_pose(&self, body_id: JoltBodyId) -> Result<JoltBodyPose, JoltError> {
        let mut pos = [0.0_f64; 3];
        let mut rot = [0.0_f32; 4];
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_body_get_com_pose(guard.raw, body_id, pos.as_mut_ptr(), rot.as_mut_ptr())
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_body_get_com_pose",
                code: rc,
            });
        }
        Ok(JoltBodyPose { pos, rot })
    }

    /// Reads body linear velocity (m/s) and angular velocity (rad/s) in world frame.
    pub fn body_velocity(&self, body_id: JoltBodyId) -> Result<([f32; 3], [f32; 3]), JoltError> {
        let mut lin = [0.0_f32; 3];
        let mut ang = [0.0_f32; 3];
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_body_get_velocity(guard.raw, body_id, lin.as_mut_ptr(), ang.as_mut_ptr())
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_body_get_velocity",
                code: rc,
            });
        }
        Ok((lin, ang))
    }

    /// Teleports a rigid body to `pose`.
    pub fn set_body_pose(
        &mut self,
        body_id: JoltBodyId,
        pose: JoltBodyPose,
        activate: bool,
    ) -> Result<(), JoltError> {
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_body_set_pose(
                guard.raw,
                body_id,
                pose.pos.as_ptr(),
                pose.rot.as_ptr(),
                u8::from(activate),
            )
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_body_set_pose",
                code: rc,
            });
        }
        Ok(())
    }

    /// Sets linear and angular world velocities on a body.
    pub fn set_body_velocity(
        &mut self,
        body_id: JoltBodyId,
        linvel: [f32; 3],
        angvel: [f32; 3],
    ) -> Result<(), JoltError> {
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_body_set_velocity(guard.raw, body_id, linvel.as_ptr(), angvel.as_ptr())
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_body_set_velocity",
                code: rc,
            });
        }
        Ok(())
    }

    /// Applies world-frame force (N) to a dynamic body.
    pub fn add_force(&mut self, body_id: JoltBodyId, force: [f32; 3]) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_body_add_force(guard.raw, body_id, force.as_ptr());
        }
    }

    /// Applies world-frame torque (N*m) to a dynamic body.
    pub fn add_torque(&mut self, body_id: JoltBodyId, torque: [f32; 3]) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_body_add_torque(guard.raw, body_id, torque.as_ptr());
        }
    }

    /// Applies world-frame linear impulse (N*s) to a dynamic body.
    pub fn add_impulse(&mut self, body_id: JoltBodyId, impulse: [f32; 3]) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_body_add_impulse(guard.raw, body_id, impulse.as_ptr());
        }
    }

    /// Applies world-frame angular impulse (N*m*s) to a dynamic body.
    pub fn add_angular_impulse(&mut self, body_id: JoltBodyId, ang_impulse: [f32; 3]) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_body_add_angular_impulse(guard.raw, body_id, ang_impulse.as_ptr());
        }
    }

    /// Moves a kinematic body smoothly to `target` over `dt` seconds.
    pub fn move_kinematic(&mut self, body_id: JoltBodyId, target: JoltBodyPose, dt: f32) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_body_move_kinematic(
                guard.raw,
                body_id,
                target.pos.as_ptr(),
                target.rot.as_ptr(),
                dt,
            );
        }
    }

    /// Notifies Jolt broadphase after mutating a body's `HeightFieldShape`.
    pub fn notify_shape_changed(
        &mut self,
        body_id: JoltBodyId,
        update_mass_properties: bool,
        activate: bool,
    ) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_body_notify_shape_changed(
                guard.raw,
                body_id,
                u8::from(update_mass_properties),
                u8::from(activate),
            );
        }
    }

    /// Overrides the soil bearing footprint area (m^2) used by patches P2–P4.
    pub fn set_soil_footprint(&mut self, body_id: JoltBodyId, area_m2: f32) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_body_set_soil_footprint(guard.raw, body_id, area_m2);
        }
    }

    /// Creates a general hinge constraint (with optional P1 `mMotorArmature`).
    pub fn create_hinge(&mut self, desc: &JoltHingeDesc) -> Result<JoltConstraintId, JoltError> {
        let raw = ffi::SaiJoltHingeDesc {
            body1: desc.body1,
            body2: desc.body2,
            pivot1: desc.pivot1,
            pivot2: desc.pivot2,
            axis1: desc.axis1,
            axis2: desc.axis2,
            limit_min: desc.limit_min,
            limit_max: desc.limit_max,
            kp: desc.kp,
            kd: desc.kd,
            armature: desc.armature,
            max_torque: desc.max_torque,
            max_friction_torque: desc.max_friction_torque,
            init_target_angle: desc.init_target_angle,
            enable_position_motor: u8::from(desc.enable_position_motor),
            num_velocity_steps_override: desc.num_velocity_steps_override,
            num_position_steps_override: desc.num_position_steps_override,
            _pad0: 0,
        };
        let guard = self.lock_handle();
        let cid = unsafe { ffi::sai_jolt_constraint_hinge_create(guard.raw, &raw) };
        if cid == ffi::SAI_JOLT_INVALID_CONSTRAINT {
            return Err(JoltError::InvalidArgument(
                "sai_jolt_constraint_hinge_create returned INVALID_CONSTRAINT".into(),
            ));
        }
        Ok(cid)
    }

    /// Updates a hinge constraint's target angle (rad) and velocity (rad/s).
    pub fn set_hinge_motor_target(
        &mut self,
        cid: JoltConstraintId,
        target_angle: f32,
        target_vel: f32,
    ) -> Result<(), JoltError> {
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_constraint_hinge_set_motor_target(guard.raw, cid, target_angle, target_vel)
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_constraint_hinge_set_motor_target",
                code: rc,
            });
        }
        Ok(())
    }

    /// Reads current hinge angle (rad).
    pub fn hinge_angle(&self, cid: JoltConstraintId) -> Result<f32, JoltError> {
        let mut angle = 0.0_f32;
        let guard = self.lock_handle();
        let rc = unsafe { ffi::sai_jolt_constraint_hinge_get_angle(guard.raw, cid, &mut angle) };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_constraint_hinge_get_angle",
                code: rc,
            });
        }
        Ok(angle)
    }

    /// Creates a fixed weld constraint between `body1` and `body2`.
    pub fn create_fixed_constraint(
        &mut self,
        body1: JoltBodyId,
        body2: JoltBodyId,
    ) -> Result<JoltConstraintId, JoltError> {
        let guard = self.lock_handle();
        let cid = unsafe { ffi::sai_jolt_constraint_fixed_create(guard.raw, body1, body2) };
        if cid == ffi::SAI_JOLT_INVALID_CONSTRAINT {
            return Err(JoltError::InvalidArgument(
                "sai_jolt_constraint_fixed_create returned INVALID_CONSTRAINT".into(),
            ));
        }
        Ok(cid)
    }

    /// Destroys a constraint created in this world.
    pub fn destroy_constraint(&mut self, cid: JoltConstraintId) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_constraint_destroy(guard.raw, cid);
        }
    }

    /// Creates a kinematic proxy body in this (`World_Micro`) sharing a zero-copy [`JoltShape`]
    /// from `World_Macro`.
    pub fn create_proxy(
        &mut self,
        shared_shape: &JoltShape,
        init_pose: JoltBodyPose,
        friction: f32,
        restitution: f32,
    ) -> Result<JoltBodyId, JoltError> {
        let id = {
            let guard = self.lock_handle();
            unsafe {
                ffi::sai_jolt_proxy_create(
                    guard.raw,
                    shared_shape.as_ptr(),
                    init_pose.pos.as_ptr(),
                    init_pose.rot.as_ptr(),
                    friction,
                    restitution,
                )
            }
        };
        if id == ffi::SAI_JOLT_INVALID_BODY {
            return Err(JoltError::InvalidArgument(
                "sai_jolt_proxy_create returned INVALID_BODY".into(),
            ));
        }
        if let Some(l) = &shared_shape.hf_rwlock {
            self.heightfield_locks.insert(id, Arc::clone(l));
        }
        self.retained_shapes.insert(id, shared_shape.clone());
        Ok(id)
    }

    /// Steps this `World_Micro` by `substeps` covering `dt_macro`, slerping every proxy between
    /// `t0_poses` and `t1_poses` via `MoveKinematic` and returning exact accumulated reaction impulses.
    pub fn step_nested(
        &mut self,
        proxy_ids: &[JoltBodyId],
        t0_poses: &[JoltBodyPose],
        t1_poses: &[JoltBodyPose],
        substeps: u32,
        dt_macro: f32,
    ) -> Result<Vec<JoltProxyImpulse>, JoltError> {
        let n = proxy_ids.len();
        if t0_poses.len() != n || t1_poses.len() != n {
            return Err(JoltError::InvalidArgument(format!(
                "step_nested slice length mismatch: ids={n}, t0={}, t1={}",
                t0_poses.len(),
                t1_poses.len()
            )));
        }
        if !dt_macro.is_finite() || dt_macro <= 0.0 || substeps == 0 {
            return Err(JoltError::InvalidArgument(format!(
                "invalid step_nested timing: substeps={substeps}, dt_macro={dt_macro}"
            )));
        }
        let t0_raw: Vec<ffi::SaiJoltBodyPose> = t0_poses.iter().copied().map(JoltBodyPose::to_ffi).collect();
        let t1_raw: Vec<ffi::SaiJoltBodyPose> = t1_poses.iter().copied().map(JoltBodyPose::to_ffi).collect();
        let mut out_raw = vec![ffi::SaiJoltProxyImpulse::default(); n];

        let _hf_guards = self.lock_heightfields_read();
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_world_step_nested(
                guard.raw,
                proxy_ids.as_ptr(),
                t0_raw.as_ptr(),
                t1_raw.as_ptr(),
                n as u32,
                substeps,
                dt_macro,
                out_raw.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_world_step_nested",
                code: rc,
            });
        }
        Ok(out_raw
            .into_iter()
            .map(|r| JoltProxyImpulse {
                proxy_body_id: r.proxy_body_id,
                linear_impulse: r.linear_impulse,
                angular_impulse: r.angular_impulse,
                total_normal_impulse: r.total_normal_impulse,
                contact_events: r.contact_events,
            })
            .collect())
    }

    /// Casts the Goose V3 `17x11` ego-yaw downward height scan (hits floor/terrain/vehicle/proxy;
    /// ignores robot/overhang/cargo).
    pub fn cast_height_scan_17x11(
        &self,
        root_pos_engine: [f64; 3],
        yaw_rad: f32,
        ray_start_above_root_m: f32,
        ray_length_m: f32,
        min_rel_h: f32,
        max_rel_h: f32,
    ) -> Result<[f32; ffi::SAI_JOLT_HEIGHT_SCAN_DIM], JoltError> {
        let mut out = [min_rel_h; ffi::SAI_JOLT_HEIGHT_SCAN_DIM];
        let _hf_guards = self.lock_heightfields_read();
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_cast_height_scan_17x11(
                guard.raw,
                root_pos_engine.as_ptr(),
                yaw_rad,
                ray_start_above_root_m,
                ray_length_m,
                min_rel_h,
                max_rel_h,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_cast_height_scan_17x11",
                code: rc,
            });
        }
        Ok(out)
    }

    /// Casts one ray filtered by `layer_mask` (bitwise OR of [`JoltObjectLayer::bit`]).
    pub fn cast_ray(
        &self,
        origin: [f64; 3],
        dir_len: [f32; 3],
        layer_mask: u32,
    ) -> Result<JoltRayHit, JoltError> {
        let mut raw = ffi::SaiJoltRayHit::default();
        let _hf_guards = self.lock_heightfields_read();
        let guard = self.lock_handle();
        let rc = unsafe {
            ffi::sai_jolt_cast_ray(
                guard.raw,
                origin.as_ptr(),
                dir_len.as_ptr(),
                layer_mask,
                &mut raw,
            )
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_cast_ray",
                code: rc,
            });
        }
        Ok(JoltRayHit {
            hit: raw.hit != 0,
            body_id: raw.body_id,
            object_layer: JoltObjectLayer::from_raw(raw.object_layer),
            fraction: raw.fraction,
            hit_pos: raw.hit_pos,
            hit_normal: raw.hit_normal,
        })
    }

    /// Attaches or updates soil bearing parameters activating Jolt patches P2–P4.
    ///
    /// Validates that any provided per-cell arrays contain at least `cells_x * cells_z` floats
    /// before crossing FFI.
    pub fn set_soil_grid(&mut self, cfg: &JoltSoilGridConfig) -> Result<(), JoltError> {
        let expected = (cfg.cells_x as usize)
            .checked_mul(cfg.cells_z as usize)
            .ok_or_else(|| {
                JoltError::InvalidArgument(format!(
                    "set_soil_grid cells overflow: {}x{}",
                    cfg.cells_x, cfg.cells_z
                ))
            })?;
        for (name, arr) in [
            ("max_pressure_pa", &cfg.max_pressure_pa),
            ("stiffness_pa_per_m", &cfg.stiffness_pa_per_m),
            ("damping_pa_s_per_m", &cfg.damping_pa_s_per_m),
        ] {
            if let Some(v) = arr {
                if expected > 0 && v.len() < expected {
                    return Err(JoltError::InvalidArgument(format!(
                        "set_soil_grid {name} len {} < cells_x*cells_z ({expected})",
                        v.len()
                    )));
                }
            }
        }
        let desc = ffi::SaiJoltSoilGridDesc {
            terrain_body_id: cfg.terrain_body_id.unwrap_or(ffi::SAI_JOLT_INVALID_BODY),
            origin_x: cfg.origin_x,
            origin_z: cfg.origin_z,
            cell_size: cfg.cell_size,
            cells_x: cfg.cells_x,
            cells_z: cfg.cells_z,
            max_pressure_pa: if expected > 0 {
                cfg.max_pressure_pa
                    .as_ref()
                    .map_or(std::ptr::null(), Vec::as_ptr)
            } else {
                std::ptr::null()
            },
            stiffness_pa_per_m: if expected > 0 {
                cfg.stiffness_pa_per_m
                    .as_ref()
                    .map_or(std::ptr::null(), Vec::as_ptr)
            } else {
                std::ptr::null()
            },
            damping_pa_s_per_m: if expected > 0 {
                cfg.damping_pa_s_per_m
                    .as_ref()
                    .map_or(std::ptr::null(), Vec::as_ptr)
            } else {
                std::ptr::null()
            },
            default_max_pressure_pa: cfg.default_max_pressure_pa,
            default_stiffness_pa_per_m: cfg.default_stiffness_pa_per_m,
            default_damping_pa_s_per_m: cfg.default_damping_pa_s_per_m,
            default_footprint_area_m2: cfg.default_footprint_area_m2,
        };
        let guard = self.lock_handle();
        let rc = unsafe { ffi::sai_jolt_world_set_soil_grid(guard.raw, &desc) };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_world_set_soil_grid",
                code: rc,
            });
        }
        Ok(())
    }

    /// Disables soil bearing overrides so rigid contacts use standard Jolt solver behavior.
    pub fn clear_soil_grid(&mut self) {
        let guard = self.lock_handle();
        unsafe {
            ffi::sai_jolt_world_clear_soil_grid(guard.raw);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_bounds_guards_reject_short_heightfield_and_soil_grid_slices() {
        let mut hf = JoltShape::new_heightfield(&JoltHeightFieldConfig {
            samples: vec![0.0; 16 * 16],
            sample_count: 16,
            block_size: 4,
            ..JoltHeightFieldConfig::default()
        })
        .expect("create 16x16 heightfield");

        assert!(hf.heightfield_set_heights(0, 0, 4, 4, &[0.0; 15], 4).is_err());
        assert!(hf.heightfield_set_heights(0, 0, 4, 4, &[0.0; 16], 3).is_err());
        assert!(hf.heightfield_set_heights(0, 0, 4, 4, &[0.0; 16], -4).is_err());
        assert!(hf.heightfield_set_heights(0, 0, 0, 4, &[0.0; 16], 4).is_err());
        assert!(hf.heightfield_set_heights(0, 0, 4, 4, &[1.0; 16], 4).is_ok());

        let mut w = JoltWorld::new(JoltWorldConfig::default()).expect("create world");
        let bad_soil = JoltSoilGridConfig {
            cells_x: 4,
            cells_z: 4,
            max_pressure_pa: Some(vec![10_000.0; 15]),
            ..JoltSoilGridConfig::default()
        };
        assert!(w.set_soil_grid(&bad_soil).is_err());

        let ok_soil = JoltSoilGridConfig {
            cells_x: 4,
            cells_z: 4,
            max_pressure_pa: Some(vec![10_000.0; 16]),
            ..JoltSoilGridConfig::default()
        };
        assert!(w.set_soil_grid(&ok_soil).is_ok());
        w.clear_soil_grid();
    }
}
