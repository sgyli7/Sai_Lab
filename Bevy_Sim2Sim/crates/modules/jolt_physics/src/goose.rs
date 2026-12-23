//! Goose V0.3R3 Jolt 5.6.0 articulation builder, cargo spawner, read-only body frame, and
//! closed-loop 50 Hz `GooseDualPolicyController` <-> 100/200/400 Hz Jolt runtime.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use robot_minigame::basis::{engine_to_source_rotation, engine_to_source_vector};
use robot_minigame::goose::{
    GooseBundle, GooseDualPolicyController, GooseMode, GooseSensorInput, GooseV3PolicyRegistry,
    V3_FOOT_CONTACT_FORCE_THRESHOLD_N, V3_HEIGHT_SCAN_DIM, V3_HEIGHT_SCAN_NY, V3_NUM_JOINTS,
    V3_OBS_DIM, V3SafetyConfig, V3StepOptions, V3System15Sensors, V3Telemetry,
    proj_gravity_from_source_quat_wxyz, yaw_from_source_quat_wxyz,
};
use serde::{Deserialize, Serialize};

use crate::error::JoltError;
use crate::ffi;
use crate::world::{
    JoltBodyDesc, JoltBodyId, JoltBodyPose, JoltMassOverride, JoltMotionType, JoltObjectLayer,
    JoltShape, JoltSubShape, JoltWorld, JoltWorldConfig, JoltWorldHandle,
};

/// Cargo box variants matching Goose V3 pickup tasks (`standard`, `blue`, `red`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GooseCargoKind {
    Standard,
    Blue,
    Red,
}

impl GooseCargoKind {
    /// Physical box half-extents `[hx, hy, hz]` (m) in engine Y-up basis.
    #[must_use]
    pub const fn half_extents_m(self) -> [f32; 3] {
        match self {
            Self::Standard => [0.055, 0.045, 0.055],
            Self::Blue => [0.050, 0.040, 0.050],
            Self::Red => [0.060, 0.035, 0.050],
        }
    }

    /// Cargo mass (kg) matching lightweight graspable payloads.
    #[must_use]
    pub const fn mass_kg(self) -> f32 {
        match self {
            Self::Standard => 0.25,
            Self::Blue => 0.18,
            Self::Red => 0.30,
        }
    }

    /// Canonical lowercase label (`"standard"`, `"blue"`, `"red"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Blue => "blue",
            Self::Red => "red",
        }
    }
}

/// Spawns a dynamic cargo prop box on `LAYER_CARGO_PROP` and returns `(body_id, shape)`.
pub fn spawn_cargo_box(
    world: &mut JoltWorld,
    kind: GooseCargoKind,
    pos_engine: [f64; 3],
    rot_engine: [f32; 4],
) -> Result<(JoltBodyId, JoltShape), JoltError> {
    let shape = JoltShape::new_box(kind.half_extents_m(), 0.002)?;
    let desc = JoltBodyDesc {
        shape: Some(shape.clone()),
        pos: pos_engine,
        rot: rot_engine,
        motion_type: JoltMotionType::Dynamic,
        object_layer: JoltObjectLayer::CargoProp,
        mass_override: JoltMassOverride::ProvideMass {
            mass_kg: kind.mass_kg(),
        },
        friction: 0.75,
        restitution: 0.0,
        allow_sleeping: false,
        ..JoltBodyDesc::default()
    };
    let id = world.create_body(&desc)?;
    Ok((id, shape))
}

/// Coordinate helper: MuJoCo Z-up `[x, y, z]` -> engine Y-up `[x, z, -y]`.
#[must_use]
pub fn src_to_eng_vec3(s: [f64; 3]) -> [f32; 3] {
    [s[0] as f32, s[2] as f32, -s[1] as f32]
}

/// Double-precision coordinate helper: MuJoCo Z-up `[x, y, z]` -> engine Y-up `[x, z, -y]`.
#[must_use]
pub fn src_to_eng_pos(s: [f64; 3]) -> [f64; 3] {
    [s[0], s[2], -s[1]]
}

/// Similarity transform `I_engine = P * I_source * P^T` for `P([x, y, z]) = [x, z, -y]`.
#[must_use]
pub fn src_to_eng_inertia_3x3(m: [[f64; 3]; 3]) -> [f32; 9] {
    [
        m[0][0] as f32,
        m[0][2] as f32,
        -m[0][1] as f32,
        m[2][0] as f32,
        m[2][2] as f32,
        -m[2][1] as f32,
        -m[1][0] as f32,
        -m[1][2] as f32,
        m[1][1] as f32,
    ]
}

fn normalize_quat_xyzw(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1.0e-12 && n2.is_finite() {
        let inv = n2.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn rotate_vec_by_quat_xyzw(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [qx, qy, qz, qw] = normalize_quat_xyzw(q);
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    ]
}

fn rotate_vec_by_quat_conj_xyzw(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [qx, qy, qz, qw] = normalize_quat_xyzw(q);
    rotate_vec_by_quat_xyzw([-qx, -qy, -qz, qw], v)
}

fn load_obj_vertices_engine(path: &Path) -> Result<Vec<f32>, JoltError> {
    let text = fs::read_to_string(path)?;
    let mut pts = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("v ") {
            let mut it = rest.split_whitespace();
            if let (Some(xs), Some(ys), Some(zs)) = (it.next(), it.next(), it.next()) {
                if let (Ok(x), Ok(y), Ok(z)) =
                    (xs.parse::<f32>(), ys.parse::<f32>(), zs.parse::<f32>())
                {
                    // MuJoCo Z-up -> Engine Y-up [x, z, -y]
                    pts.push(x);
                    pts.push(z);
                    pts.push(-y);
                }
            }
        }
    }
    Ok(pts)
}

fn quat_mul_xyzw(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    normalize_quat_xyzw([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ])
}

fn quat_from_axis_angle_xyzw(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if n < 1.0e-8 || !angle_rad.is_finite() || angle_rad.abs() < 1.0e-9 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let half = 0.5 * angle_rad;
    let s = half.sin() / n;
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

fn extract_xml_attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=\"");
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Parses world-colliding (`conaffinity & 1 != 0`) frozen contact mesh `.obj` paths per body
/// directly from the variant's read-only `robot.xml`.
fn parse_xml_contact_meshes(variant_dir: &Path) -> BTreeMap<String, Vec<String>> {
    let xml_path = variant_dir.join("robot.xml");
    let Ok(xml) = fs::read_to_string(&xml_path) else {
        return BTreeMap::new();
    };
    let mut mesh_files: BTreeMap<String, String> = BTreeMap::new();
    let mut body_meshes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut body_stack: Vec<String> = Vec::new();

    for raw_line in xml.lines() {
        let line = raw_line.trim();
        if line.starts_with("<mesh ") {
            if let (Some(name), Some(file)) =
                (extract_xml_attr(line, "name"), extract_xml_attr(line, "file"))
            {
                mesh_files.insert(name.to_owned(), file.to_owned());
            }
        } else if line.starts_with("<body ") {
            if let Some(name) = extract_xml_attr(line, "name") {
                body_stack.push(name.to_owned());
            }
        } else if line.starts_with("</body>") {
            body_stack.pop();
        } else if line.starts_with("<geom ") {
            if let Some(cur_body) = body_stack.last() {
                let is_mesh = extract_xml_attr(line, "type") == Some("mesh");
                let conaffinity = extract_xml_attr(line, "conaffinity")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                if is_mesh && (conaffinity & 1) != 0 {
                    if let Some(mesh_name) = extract_xml_attr(line, "mesh") {
                        if let Some(file_rel) = mesh_files.get(mesh_name) {
                            body_meshes
                                .entry(cur_body.clone())
                                .or_default()
                                .push(file_rel.clone());
                        }
                    }
                }
            }
        }
    }
    body_meshes
}

fn build_body_compound_from_objs(
    variant_dir: &Path,
    rel_paths: &[String],
) -> Result<Option<JoltShape>, JoltError> {
    let mut sub_shapes = Vec::new();
    for rel in rel_paths {
        let full = variant_dir.join(rel);
        if let Ok(pts) = load_obj_vertices_engine(&full) {
            if pts.len() >= 12 {
                if let Ok(hull) = JoltShape::new_convex_hull(&pts, 0.002) {
                    sub_shapes.push(hull);
                }
            }
        }
    }
    match sub_shapes.len() {
        0 => Ok(None),
        1 => Ok(Some(sub_shapes.remove(0))),
        _ => {
            let subs: Vec<JoltSubShape> = sub_shapes
                .into_iter()
                .map(|s| JoltSubShape::with_offset(s, [0.0, 0.0, 0.0]))
                .collect();
            Ok(Some(JoltShape::new_compound(&subs)?))
        }
    }
}

fn make_box_offset_shape(center: [f32; 3], half: [f32; 3]) -> Result<JoltShape, JoltError> {
    let box_shape = JoltShape::new_box(half, 0.002)?;
    JoltShape::new_compound(&[JoltSubShape::with_offset(box_shape, center)])
}

fn make_sole_shape(bundle: &GooseBundle, suffix: &str) -> Result<JoltShape, JoltError> {
    for rel in bundle.mesh_assets.keys() {
        if !rel.contains("vis_") && rel.ends_with(suffix) {
            let path = bundle.variant_dir.join(rel);
            if let Ok(pts) = load_obj_vertices_engine(&path) {
                if pts.len() >= 12 {
                    if let Ok(hull) = JoltShape::new_convex_hull(&pts, 0.002) {
                        return Ok(hull);
                    }
                }
            }
        }
    }
    // Exact bounding sole fallback matching native/jolt_bridge/sai_jolt_tests.cpp.
    make_box_offset_shape([0.03582, -0.06496, 0.0], [0.088, 0.00604, 0.044])
}

/// Returns the exact Goose V0.3R3 36 V / 22 V hardware actuator piecewise-linear torque-speed
/// envelope `(count, speed_rad_s[8], torque_nm[8])` matching MuJoCo `V3ImplicitDrive::available`.
fn goose_v3_torque_speed_curve(joint_name: &str) -> (u32, [f32; 8], [f32; 8]) {
    let mut spd = [0.0_f32; 8];
    let mut trq = [0.0_f32; 8];
    let pts: &[(f32, f32)] = match joint_name {
        // rs05 (48V -> 36V derate 0.75): peak 5.5, rated 1.6 @ 100 rpm, free @ 480 rpm
        "neck_yaw" => &[(0.0, 5.5), (7.853_982, 1.6), (37.699_112, 0.0)],
        // rs00 (48V -> 36V derate 0.75): peak 14.0, rated 5.0 @ 100 rpm, free @ 315 rpm
        "neck_pitch" | "right_hip_yaw" | "left_hip_yaw" => {
            &[(0.0, 14.0), (7.853_982, 5.0), (24.740_042, 0.0)]
        }
        // OEM neck_mid_pitch: rated 8.0 @ 40 rpm, free @ 52 rpm
        "neck_mid_pitch" => &[(0.0, 8.0), (4.188_79, 8.0), (5.445_427, 0.0)],
        // OEM head_pitch: rated 2.5 @ 120 rpm, free @ 150 rpm
        "head_pitch" => &[(0.0, 2.5), (12.566_371, 2.5), (15.707_963, 0.0)],
        // xc330 (6V): peak 0.18, rated 0.14 @ 37 rpm, free @ 155 rpm
        "head_roll" => &[(0.0, 0.18), (3.874_631, 0.14), (16.231_562, 0.0)],
        // sts3250 (12V): peak 4.9, rated 1.6 @ 31.25 rpm, free @ 75 rpm
        "beak_input_rotor" => &[(0.0, 4.9), (3.272_492, 1.6), (7.853_982, 0.0)],
        // dm_j4340p_2ec_v1_1 (48V -> 36V derate 0.75): peak 27.0, rated 9.0 @ 36 rpm, free @ 112 rpm
        "right_hip_roll" | "left_hip_roll" | "right_hip_pitch" | "left_hip_pitch"
        | "right_knee_pitch" | "left_knee_pitch" => {
            &[(0.0, 27.0), (2.827_433, 9.0), (8.796_459, 0.0)]
        }
        // ak45_36_v3 on 22V ankle bus (22/24 speed scale): 12.0 Nm flat to 3.07 rad/s, 0 at 4.99 rad/s
        "right_ankle_pitch" | "left_ankle_pitch" => &[
            (0.0, 12.0),
            (3.071_78, 12.0),
            (3.455_752, 10.0),
            (3.839_724, 8.0),
            (4.223_697, 6.0),
            (4.991_642, 0.0),
        ],
        // ak45_10_v3 on 22V ankle bus (22/24 speed scale): 7.0 Nm -> 2.5 Nm @ 11.52 -> 0 @ 14.40 rad/s
        "right_ankle_roll" | "left_ankle_roll" => {
            &[(0.0, 7.0), (11.519_173, 2.5), (14.398_966, 0.0)]
        }
        _ => &[],
    };
    for (k, &(s, t)) in pts.iter().enumerate() {
        spd[k] = s;
        trq[k] = t;
    }
    (pts.len() as u32, spd, trq)
}

/// Spawn configuration for [`GooseJoltArticulation::from_bundle_with_spawn`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GooseSpawnSpec {
    /// Additional world translation offset applied to `torso` in engine Y-up meters.
    pub root_offset_engine: [f64; 3],
    /// Initial world orientation quaternion `[x, y, z, w]` of `torso` in engine Y-up basis.
    pub root_rot_engine: [f32; 4],
    /// Initial 18 driven joint angles (rad) applied via exact forward kinematics at spawn.
    pub initial_qpos: [f32; V3_NUM_JOINTS],
    /// Initial 18 driven joint motor target angles (rad).
    pub initial_targets: [f32; V3_NUM_JOINTS],
    /// When `true`, spawns `torso` as static/fixed (for zero-gravity 18-joint step calibration).
    pub fixed_root: bool,
    /// When `true` (default), loads all world-colliding `frozen_contact_*.obj` convex-hull compounds
    /// from the variant's read-only `robot.xml` so every link matches MuJoCo 1:1.
    pub use_full_xml_colliders: bool,
}

impl Default for GooseSpawnSpec {
    fn default() -> Self {
        Self {
            root_offset_engine: [0.0, 0.0, 0.0],
            root_rot_engine: [0.0, 0.0, 0.0, 1.0],
            initial_qpos: [0.0; V3_NUM_JOINTS],
            initial_targets: [0.0; V3_NUM_JOINTS],
            fixed_root: false,
            use_full_xml_colliders: true,
        }
    }
}

/// Configuration for [`GooseJoltArticulation`] and [`GooseJoltRuntime`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GooseJoltConfig {
    /// Micro physics stepping rate in Hz (default `200`; supports `100` / `200` / `400`).
    pub micro_hz: u32,
    /// Cerebellum ONNX policy rate in Hz (default `50`).
    pub policy_hz: u32,
    /// Unique non-zero collision group ID disabling intra-robot self-collision.
    pub collision_group_id: u32,
    /// Foot/shell Coulomb friction coefficient (default `0.65`).
    pub friction: f32,
    /// Minimum principal inertia floor (kg*m^2, default `1e-6`).
    pub min_principal_inertia: f32,
    /// 1-substep pose finite-difference velocity EMA factor (default `0.5`).
    pub velocity_ema_alpha: f32,
    /// Start height offset above torso origin for `17x11` height scan rays (m).
    pub ray_start_above_root_m: f32,
    /// Downward ray length for `17x11` height scan rays (m).
    pub ray_length_m: f32,
    /// Minimum clamped relative height in `17x11` scan (m).
    pub min_rel_h: f32,
    /// Maximum clamped relative height in `17x11` scan (m).
    pub max_rel_h: f32,
}

impl Default for GooseJoltConfig {
    fn default() -> Self {
        Self {
            micro_hz: 200,
            policy_hz: 50,
            collision_group_id: 1,
            friction: 0.65,
            min_principal_inertia: 1.0e-6,
            velocity_ema_alpha: 0.5,
            ray_start_above_root_m: 1.5,
            ray_length_m: 3.5,
            min_rel_h: -1.0,
            max_rel_h: 0.6,
        }
    }
}

impl GooseJoltConfig {
    /// Number of micro physics substeps executed per 50 Hz policy step (`>= 1`).
    #[must_use]
    pub fn substeps_per_policy_tick(&self) -> u32 {
        (self.micro_hz / self.policy_hz.max(1)).max(1)
    }

    /// Micro physics timestep in seconds (`1 / micro_hz`).
    #[must_use]
    pub fn dt_micro(&self) -> f32 {
        1.0 / (self.micro_hz.max(1) as f32)
    }
}

/// Read-only snapshot of all 21 Goose body poses and contacts for `rendering_minigame` & HUD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GooseBodyFrame {
    pub body_names: Vec<String>,
    /// All 21 body world poses in Bevy/Jolt Y-up basis (`rot = [x, y, z, w]`).
    pub poses_engine: Vec<JoltBodyPose>,
    /// All 21 body world poses in MuJoCo Source Z-up basis (`rot = [x, y, z, w]` converted via `engine_to_source`).
    pub poses_source: Vec<JoltBodyPose>,
    pub root_pos_engine: [f64; 3],
    pub root_rot_engine: [f32; 4],
    pub root_pos_source: [f64; 3],
    pub root_rot_source_wxyz: [f32; 4],
    pub qpos: [f32; V3_NUM_JOINTS],
    pub qvel: [f32; V3_NUM_JOINTS],
    pub left_sole_force_n: f32,
    pub right_sole_force_n: f32,
    pub head_beak_force_n: f32,
    pub left_sole_contacts: u32,
    pub right_sole_contacts: u32,
    pub com_height_m: f32,
    pub up_z: f32,
    pub sim_time_s: f64,
}

/// RAII handle owning one articulated Goose V0.3R3 (`21` bodies, `18` driven hinges + passive beak 4-bar loop).
pub struct GooseJoltArticulation {
    world: Arc<Mutex<JoltWorldHandle>>,
    raw: *mut ffi::SaiJoltArticulation,
    _shapes: Vec<JoltShape>,
    body_names: Vec<String>,
    body_masses_kg: Vec<f32>,
    body_com_local_eng: Vec<[f32; 3]>,
    total_mass_kg: f64,
    root_body_idx: usize,
    root_body_id: JoltBodyId,
}

unsafe impl Send for GooseJoltArticulation {}

impl Drop for GooseJoltArticulation {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Ok(guard) = self.world.lock() {
                unsafe {
                    ffi::sai_jolt_articulation_destroy(guard.raw, self.raw);
                }
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

impl GooseJoltArticulation {
    /// Spawns a complete Goose V0.3R3 (`light` or `heavy`) articulation from a frozen [`GooseBundle`]
    /// at `world_offset_engine` (Y-up meters) using default upright neutral pose.
    pub fn from_bundle(
        world: &mut JoltWorld,
        bundle: &GooseBundle,
        world_offset_engine: [f64; 3],
        cfg: &GooseJoltConfig,
    ) -> Result<Self, JoltError> {
        let spawn = GooseSpawnSpec {
            root_offset_engine: world_offset_engine,
            ..GooseSpawnSpec::default()
        };
        Self::from_bundle_with_spawn(world, bundle, &spawn, cfg)
    }

    /// Spawns a complete Goose V0.3R3 (`light` or `heavy`) articulation with explicit root pose,
    /// FK-posed `initial_qpos`, optional `fixed_root`, and full `robot.xml` contact convex hulls.
    pub fn from_bundle_with_spawn(
        world: &mut JoltWorld,
        bundle: &GooseBundle,
        spawn: &GooseSpawnSpec,
        cfg: &GooseJoltConfig,
    ) -> Result<Self, JoltError> {
        if bundle.bodies.len() > ffi::SAI_JOLT_MAX_ART_BODIES {
            return Err(JoltError::InvalidArgument(format!(
                "bundle has {} bodies > SAI_JOLT_MAX_ART_BODIES ({})",
                bundle.bodies.len(),
                ffi::SAI_JOLT_MAX_ART_BODIES
            )));
        }
        let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
        let mut origins_src: Vec<[f64; 3]> = Vec::with_capacity(bundle.bodies.len());
        let mut origins_eng: Vec<[f64; 3]> = Vec::with_capacity(bundle.bodies.len());
        let mut body_names = Vec::with_capacity(bundle.bodies.len());
        let mut body_masses_kg = Vec::with_capacity(bundle.bodies.len());
        let mut body_com_local_eng = Vec::with_capacity(bundle.bodies.len());

        for (idx, b) in bundle.bodies.iter().enumerate() {
            name_to_idx.insert(b.name.as_str(), idx);
            let o_src = b.origin_world_zero_m();
            origins_src.push(o_src);
            origins_eng.push(src_to_eng_pos(o_src));
            body_names.push(b.name.clone());
            body_masses_kg.push(b.mass_kg as f32);
            body_com_local_eng.push(src_to_eng_vec3(b.com_local_m));
        }

        let root_body_idx = *name_to_idx
            .get("torso")
            .ok_or_else(|| JoltError::InvalidArgument("bundle missing 'torso' body".into()))?;

        // Exact forward kinematics for root_rot_engine + initial_qpos across all 21 bodies.
        let root_rot = normalize_quat_xyzw(spawn.root_rot_engine);
        let mut fk_pos_eng: Vec<[f64; 3]> = vec![[0.0; 3]; bundle.bodies.len()];
        let mut fk_rot_eng: Vec<[f32; 4]> = vec![root_rot; bundle.bodies.len()];
        fk_pos_eng[root_body_idx] = [
            origins_eng[root_body_idx][0] + spawn.root_offset_engine[0],
            origins_eng[root_body_idx][1] + spawn.root_offset_engine[1],
            origins_eng[root_body_idx][2] + spawn.root_offset_engine[2],
        ];
        fk_rot_eng[root_body_idx] = root_rot;

        for (j_idx, j) in bundle.joints.iter().enumerate() {
            let pidx = *name_to_idx.get(j.parent.as_str()).ok_or_else(|| {
                JoltError::InvalidArgument(format!("missing parent body '{}'", j.parent))
            })?;
            let cidx = *name_to_idx.get(j.name.as_str()).ok_or_else(|| {
                JoltError::InvalidArgument(format!("missing child body '{}'", j.name))
            })?;
            let p1_eng = src_to_eng_vec3([
                j.pivot_world_at_zero_m[0] - origins_src[pidx][0],
                j.pivot_world_at_zero_m[1] - origins_src[pidx][1],
                j.pivot_world_at_zero_m[2] - origins_src[pidx][2],
            ]);
            let p2_eng = src_to_eng_vec3([
                j.pivot_world_at_zero_m[0] - origins_src[cidx][0],
                j.pivot_world_at_zero_m[1] - origins_src[cidx][1],
                j.pivot_world_at_zero_m[2] - origins_src[cidx][2],
            ]);
            let axis_eng = src_to_eng_vec3(j.axis_parent);
            let q_init = spawn
                .initial_qpos
                .get(j_idx)
                .copied()
                .unwrap_or(0.0)
                .clamp(j.range_rad[0] as f32, j.range_rad[1] as f32);
            let q_local = quat_from_axis_angle_xyzw(axis_eng, q_init);
            let p_world_off = rotate_vec_by_quat_xyzw(fk_rot_eng[pidx], p1_eng);
            let pivot_world = [
                fk_pos_eng[pidx][0] + f64::from(p_world_off[0]),
                fk_pos_eng[pidx][1] + f64::from(p_world_off[1]),
                fk_pos_eng[pidx][2] + f64::from(p_world_off[2]),
            ];
            let child_rot = quat_mul_xyzw(fk_rot_eng[pidx], q_local);
            let c_world_off = rotate_vec_by_quat_xyzw(child_rot, p2_eng);
            fk_rot_eng[cidx] = child_rot;
            fk_pos_eng[cidx] = [
                pivot_world[0] - f64::from(c_world_off[0]),
                pivot_world[1] - f64::from(c_world_off[1]),
                pivot_world[2] - f64::from(c_world_off[2]),
            ];
        }

        // Propagate passive beak bodies rigidly from their parent links.
        for (parent_name, child_name) in [
            ("head_roll", "beak_hinge"),
            ("beak_input_rotor", "beak_coupler_link"),
        ] {
            if let (Some(&pidx), Some(&cidx)) =
                (name_to_idx.get(parent_name), name_to_idx.get(child_name))
            {
                let rel_eng = [
                    (origins_eng[cidx][0] - origins_eng[pidx][0]) as f32,
                    (origins_eng[cidx][1] - origins_eng[pidx][1]) as f32,
                    (origins_eng[cidx][2] - origins_eng[pidx][2]) as f32,
                ];
                let off = rotate_vec_by_quat_xyzw(fk_rot_eng[pidx], rel_eng);
                fk_rot_eng[cidx] = fk_rot_eng[pidx];
                fk_pos_eng[cidx] = [
                    fk_pos_eng[pidx][0] + f64::from(off[0]),
                    fk_pos_eng[pidx][1] + f64::from(off[1]),
                    fk_pos_eng[pidx][2] + f64::from(off[2]),
                ];
            }
        }

        // Build per-body collision shapes: prefer exact frozen contact convex hulls from robot.xml.
        let xml_meshes = if spawn.use_full_xml_colliders {
            parse_xml_contact_meshes(&bundle.variant_dir)
        } else {
            BTreeMap::new()
        };
        let mut owned_shapes: Vec<JoltShape> = Vec::new();
        let mut per_body_shape_idx: Vec<Option<usize>> = vec![None; bundle.bodies.len()];

        for (idx, b) in bundle.bodies.iter().enumerate() {
            let mut chosen: Option<JoltShape> = None;
            if let Some(rels) = xml_meshes.get(&b.name) {
                chosen = build_body_compound_from_objs(&bundle.variant_dir, rels)?;
            }
            if chosen.is_none() {
                chosen = match b.name.as_str() {
                    "right_ankle_roll" => {
                        Some(make_sole_shape(bundle, "right_flat_rounded_sole.obj")?)
                    }
                    "left_ankle_roll" => {
                        Some(make_sole_shape(bundle, "left_flat_rounded_sole.obj")?)
                    }
                    "torso" => Some(make_box_offset_shape(
                        [-0.049, 0.354, 0.0],
                        [0.115, 0.140, 0.105],
                    )?),
                    "head_roll" => Some(make_box_offset_shape(
                        [0.075, 0.005, 0.0],
                        [0.065, 0.045, 0.048],
                    )?),
                    "right_knee_pitch" => Some(make_box_offset_shape(
                        [0.011, -0.057, 0.015],
                        [0.037, 0.105, 0.052],
                    )?),
                    "left_knee_pitch" => Some(make_box_offset_shape(
                        [0.011, -0.057, -0.015],
                        [0.037, 0.105, 0.052],
                    )?),
                    _ => None,
                };
            }
            if let Some(shape) = chosen {
                per_body_shape_idx[idx] = Some(owned_shapes.len());
                owned_shapes.push(shape);
            }
        }

        let mut bdescs: Vec<ffi::SaiJoltArticulationBodyDesc> =
            Vec::with_capacity(bundle.bodies.len());
        for (idx, b) in bundle.bodies.iter().enumerate() {
            let shape_ptr = per_body_shape_idx[idx]
                .map(|si| owned_shapes[si].as_ptr())
                .unwrap_or(std::ptr::null());
            let mut bd = ffi::SaiJoltArticulationBodyDesc {
                shape: shape_ptr,
                init_pos: fk_pos_eng[idx],
                init_rot: fk_rot_eng[idx],
                mass_kg: b.mass_kg as f32,
                com_local: body_com_local_eng[idx],
                inertia_com_3x3: src_to_eng_inertia_3x3(b.inertia_at_com_body_kg_m2),
                friction: cfg.friction,
                restitution: 0.0,
                soil_footprint_area_m2: 0.0,
                is_fixed: u8::from(spawn.fixed_root && idx == root_body_idx),
                is_left_sole: 0,
                is_right_sole: 0,
                is_head_beak: 0,
            };
            match b.name.as_str() {
                "right_ankle_roll" => {
                    bd.is_right_sole = 1;
                    bd.soil_footprint_area_m2 = 0.176 * 0.088;
                }
                "left_ankle_roll" => {
                    bd.is_left_sole = 1;
                    bd.soil_footprint_area_m2 = 0.176 * 0.088;
                }
                "torso" => {
                    bd.soil_footprint_area_m2 = 0.055;
                }
                "left_knee_pitch" | "right_knee_pitch" => {
                    bd.soil_footprint_area_m2 = 0.018;
                }
                "left_hip_pitch" | "right_hip_pitch" => {
                    bd.soil_footprint_area_m2 = 0.014;
                }
                "left_hip_roll" | "right_hip_roll" | "left_hip_yaw" | "right_hip_yaw" => {
                    bd.soil_footprint_area_m2 = 0.008;
                }
                "neck_yaw" | "neck_pitch" | "neck_mid_pitch" => {
                    bd.soil_footprint_area_m2 = 0.010;
                }
                "head_roll" | "head_pitch" => {
                    bd.is_head_beak = 1;
                    bd.soil_footprint_area_m2 = 0.012;
                }
                "beak_hinge" | "beak_coupler_link" | "beak_input_rotor" => {
                    bd.is_head_beak = 1;
                }
                _ => {}
            }
            bdescs.push(bd);
        }

        // 18 driven hinges from contract.json
        let mut hdescs: Vec<ffi::SaiJoltArticulationHingeDesc> =
            Vec::with_capacity(bundle.joints.len() + 2);
        for (j_idx, j) in bundle.joints.iter().enumerate() {
            let pidx = *name_to_idx.get(j.parent.as_str()).ok_or_else(|| {
                JoltError::InvalidArgument(format!("missing parent body '{}'", j.parent))
            })?;
            let cidx = *name_to_idx.get(j.name.as_str()).ok_or_else(|| {
                JoltError::InvalidArgument(format!("missing child body '{}'", j.name))
            })?;
            let p_org = origins_src[pidx];
            let c_org = origins_src[cidx];
            let p1_src = [
                j.pivot_world_at_zero_m[0] - p_org[0],
                j.pivot_world_at_zero_m[1] - p_org[1],
                j.pivot_world_at_zero_m[2] - p_org[2],
            ];
            let p2_src = [
                j.pivot_world_at_zero_m[0] - c_org[0],
                j.pivot_world_at_zero_m[1] - c_org[1],
                j.pivot_world_at_zero_m[2] - c_org[2],
            ];
            let axis_eng = src_to_eng_vec3(j.axis_parent);
            let init_target = spawn
                .initial_targets
                .get(j_idx)
                .copied()
                .unwrap_or(j.q_neutral_rad as f32)
                .clamp(j.range_rad[0] as f32, j.range_rad[1] as f32);
            let (ts_count, ts_spd, ts_trq) = goose_v3_torque_speed_curve(&j.name);
            hdescs.push(ffi::SaiJoltArticulationHingeDesc {
                parent_body_idx: pidx as u32,
                child_body_idx: cidx as u32,
                pivot_parent: src_to_eng_vec3(p1_src),
                pivot_child: src_to_eng_vec3(p2_src),
                axis_parent: axis_eng,
                axis_child: axis_eng,
                limit_min: j.range_rad[0] as f32,
                limit_max: j.range_rad[1] as f32,
                kp: j.kp_nm_rad as f32,
                kd: j.kd_nm_s_rad as f32,
                passive_damping: j.damping_nm_s_rad as f32,
                frictionloss: j.frictionloss_nm as f32,
                armature: j.armature_kg_m2 as f32,
                max_torque: j.torque_peak_limit_nm as f32,
                init_target,
                is_driven: 1,
                num_velocity_steps_override: 80,
                num_position_steps_override: 8,
                use_explicit_stiffness: 1,
                torque_speed_count: ts_count,
                torque_speed_rad_s: ts_spd,
                torque_speed_nm: ts_trq,
            });
        }

        // 2 passive beak hinges + 1 closed-loop beak_distal_pin PointConstraint (matching sai_jolt_tests.cpp).
        let pitch_eng = src_to_eng_vec3([0.0, 1.0, 0.0]);
        let mut point_loops = Vec::new();
        if let (Some(&head_i), Some(&bh_i), Some(&rotor_i), Some(&coup_i)) = (
            name_to_idx.get("head_roll"),
            name_to_idx.get("beak_hinge"),
            name_to_idx.get("beak_input_rotor"),
            name_to_idx.get("beak_coupler_link"),
        ) {
            let p_bh = [
                origins_src[bh_i][0] - origins_src[head_i][0],
                origins_src[bh_i][1] - origins_src[head_i][1],
                origins_src[bh_i][2] - origins_src[head_i][2],
            ];
            hdescs.push(ffi::SaiJoltArticulationHingeDesc {
                parent_body_idx: head_i as u32,
                child_body_idx: bh_i as u32,
                pivot_parent: src_to_eng_vec3(p_bh),
                pivot_child: [0.0; 3],
                axis_parent: pitch_eng,
                axis_child: pitch_eng,
                limit_min: 0.0,
                limit_max: 0.35,
                kp: 0.0,
                kd: 0.0,
                passive_damping: 0.01,
                frictionloss: 0.0,
                armature: 1.0e-5,
                max_torque: 0.0,
                init_target: 0.0,
                is_driven: 0,
                num_velocity_steps_override: 80,
                num_position_steps_override: 8,
                use_explicit_stiffness: 0,
                torque_speed_count: 0,
                torque_speed_rad_s: [0.0; 8],
                torque_speed_nm: [0.0; 8],
            });

            let p_coup = [
                origins_src[coup_i][0] - origins_src[rotor_i][0],
                origins_src[coup_i][1] - origins_src[rotor_i][1],
                origins_src[coup_i][2] - origins_src[rotor_i][2],
            ];
            hdescs.push(ffi::SaiJoltArticulationHingeDesc {
                parent_body_idx: rotor_i as u32,
                child_body_idx: coup_i as u32,
                pivot_parent: src_to_eng_vec3(p_coup),
                pivot_child: [0.0; 3],
                axis_parent: pitch_eng,
                axis_child: pitch_eng,
                limit_min: -std::f32::consts::PI,
                limit_max: std::f32::consts::PI,
                kp: 0.0,
                kd: 0.0,
                passive_damping: 0.001,
                frictionloss: 0.0,
                armature: 1.0e-5,
                max_torque: 0.0,
                init_target: 0.0,
                is_driven: 0,
                num_velocity_steps_override: 80,
                num_position_steps_override: 8,
                use_explicit_stiffness: 0,
                torque_speed_count: 0,
                torque_speed_rad_s: [0.0; 8],
                torque_speed_nm: [0.0; 8],
            });

            point_loops.push(ffi::SaiJoltArticulationPointLoopDesc {
                body1_idx: bh_i as u32,
                body2_idx: coup_i as u32,
                anchor1: src_to_eng_vec3([-0.023_065_752, 0.035, 0.018_978_619]),
                anchor2: src_to_eng_vec3([0.014_796_248, 0.035, -0.002_462_381]),
                num_velocity_steps_override: 80,
                num_position_steps_override: 8,
                _pad0: [0; 2],
            });
        }

        let adesc = ffi::SaiJoltArticulationDesc {
            bodies: bdescs.as_ptr(),
            num_bodies: bdescs.len() as u32,
            hinges: hdescs.as_ptr(),
            num_hinges: hdescs.len() as u32,
            point_loops: if point_loops.is_empty() {
                std::ptr::null()
            } else {
                point_loops.as_ptr()
            },
            num_point_loops: point_loops.len() as u32,
            root_body_idx: root_body_idx as u32,
            collision_group_id: cfg.collision_group_id,
            min_principal_inertia: cfg.min_principal_inertia,
            velocity_ema_alpha: cfg.velocity_ema_alpha,
            max_positive_mech_power_w: 750.0,
            disable_self_collision: 0,
            _pad0: [0; 3],
        };

        // Empirically verified CAD socket-adjacent overlaps + foot-to-foot exclusion.
        // Direct hinge parent-child pairs and beak_hinge<->beak_coupler_link (point loop)
        // are auto-disabled inside sai_jolt_articulation_create when disable_self_collision == 0.
        // Kept ENABLED: torso vs *_knee_pitch, torso vs *_ankle_roll, torso vs head_roll/neck_mid_pitch,
        // and left_* vs right_* upper/lower legs.
        const EXCLUDED_SELF_PAIRS: &[(&str, &str)] = &[
            ("left_ankle_roll", "right_ankle_roll"),
            ("torso", "neck_pitch"),
            ("torso", "right_hip_roll"),
            ("torso", "left_hip_roll"),
            ("torso", "right_hip_pitch"),
            ("torso", "left_hip_pitch"),
            ("right_knee_pitch", "right_ankle_roll"),
            ("left_knee_pitch", "left_ankle_roll"),
            ("head_pitch", "beak_hinge"),
            ("head_pitch", "beak_input_rotor"),
            ("head_pitch", "beak_coupler_link"),
            ("head_roll", "beak_coupler_link"),
            ("beak_hinge", "beak_input_rotor"),
        ];

        let world_arc = world.inner_arc();
        let (raw, root_body_id) = {
            let guard = world.lock_handle();
            let raw = unsafe { ffi::sai_jolt_articulation_create(guard.raw, &adesc) };
            if raw.is_null() {
                return Err(JoltError::NullHandle("SaiJoltArticulation"));
            }
            for &(a_name, b_name) in EXCLUDED_SELF_PAIRS {
                if let (Some(&ia), Some(&ib)) = (name_to_idx.get(a_name), name_to_idx.get(b_name)) {
                    let rc = unsafe {
                        ffi::sai_jolt_articulation_disable_self_pair(raw, ia as u32, ib as u32)
                    };
                    if rc != 0 {
                        unsafe {
                            ffi::sai_jolt_articulation_destroy(guard.raw, raw);
                        }
                        return Err(JoltError::NativeCallFailed {
                            op: "sai_jolt_articulation_disable_self_pair",
                            code: rc,
                        });
                    }
                }
            }
            let mut init_st = ffi::SaiJoltArticulationState::default();
            let root_id =
                if unsafe { ffi::sai_jolt_articulation_read_state(raw, &mut init_st) } == 0
                    && root_body_idx < init_st.num_bodies as usize
                {
                    init_st.body_ids[root_body_idx]
                } else {
                    ffi::SAI_JOLT_INVALID_BODY
                };
            (raw, root_id)
        };

        Ok(Self {
            world: world_arc,
            raw,
            _shapes: owned_shapes,
            body_names,
            body_masses_kg,
            body_com_local_eng,
            total_mass_kg: bundle.total_mass_kg(),
            root_body_idx,
            root_body_id,
        })
    }

    /// Total robot assembly mass (kg).
    #[must_use]
    pub const fn total_mass_kg(&self) -> f64 {
        self.total_mass_kg
    }

    /// Body index of `torso` inside the articulation arrays.
    #[must_use]
    pub const fn root_body_idx(&self) -> usize {
        self.root_body_idx
    }

    /// Jolt rigid-body ID of `torso` inside the hosting [`JoltWorld`].
    #[must_use]
    pub const fn root_body_id(&self) -> JoltBodyId {
        self.root_body_id
    }

    /// Sets 18 driven hinge target positions (rad).
    pub fn set_joint_targets(&mut self, targets: &[f32; V3_NUM_JOINTS]) -> Result<(), JoltError> {
        let _guard = self.world.lock().expect("JoltWorld mutex poisoned");
        let rc = unsafe {
            ffi::sai_jolt_articulation_set_joint_targets(
                self.raw,
                targets.as_ptr(),
                V3_NUM_JOINTS as u32,
            )
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_articulation_set_joint_targets",
                code: rc,
            });
        }
        Ok(())
    }

    /// Sets 18 driven hinge target positions (rad) with runtime `torque_scale` derating.
    pub fn set_joint_targets_with_torque_scale(
        &mut self,
        targets: &[f32; V3_NUM_JOINTS],
        torque_scale: f32,
    ) -> Result<(), JoltError> {
        let _guard = self.world.lock().expect("JoltWorld mutex poisoned");
        let rc = unsafe {
            ffi::sai_jolt_articulation_set_joint_targets_with_torque_scale(
                self.raw,
                targets.as_ptr(),
                V3_NUM_JOINTS as u32,
                torque_scale,
            )
        };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_articulation_set_joint_targets_with_torque_scale",
                code: rc,
            });
        }
        Ok(())
    }

    /// Reads exact C++ finite-difference articulation state, joint angles, contact forces, and 21 poses.
    pub fn read_raw_state(&self) -> Result<ffi::SaiJoltArticulationState, JoltError> {
        let _guard = self.world.lock().expect("JoltWorld mutex poisoned");
        let mut st = ffi::SaiJoltArticulationState::default();
        let rc = unsafe { ffi::sai_jolt_articulation_read_state(self.raw, &mut st) };
        if rc != 0 {
            return Err(JoltError::NativeCallFailed {
                op: "sai_jolt_articulation_read_state",
                code: rc,
            });
        }
        Ok(st)
    }

    /// Computes whole-body CoM world Y elevation (m) from the 21 body poses.
    #[must_use]
    pub fn whole_body_com_y(&self, st: &ffi::SaiJoltArticulationState) -> f64 {
        let n = (st.num_bodies as usize).min(self.body_masses_kg.len());
        let mut m_sum = 0.0_f64;
        let mut my_sum = 0.0_f64;
        for i in 0..n {
            let m = f64::from(self.body_masses_kg[i]);
            let offset = rotate_vec_by_quat_xyzw(st.body_poses[i].rot, self.body_com_local_eng[i]);
            let com_y = st.body_poses[i].pos[1] + f64::from(offset[1]);
            m_sum += m;
            my_sum += m * com_y;
        }
        if m_sum > 1.0e-9 {
            my_sum / m_sum
        } else {
            st.root_pos[1]
        }
    }

    /// Builds a read-only [`GooseBodyFrame`] exposing all 21 body poses in both Y-up and Z-up bases.
    pub fn snapshot_body_frame(
        &self,
        st: &ffi::SaiJoltArticulationState,
        com_height_m: f32,
        sim_time_s: f64,
    ) -> Result<GooseBodyFrame, JoltError> {
        let n = (st.num_bodies as usize).min(self.body_names.len());
        let mut poses_engine = Vec::with_capacity(n);
        let mut poses_source = Vec::with_capacity(n);
        for i in 0..n {
            let pe = JoltBodyPose::from_ffi(st.body_poses[i]);
            let p_src = [pe.pos[0], -pe.pos[2], pe.pos[1]];
            let q_src_wxyz = engine_to_source_rotation(normalize_quat_xyzw(pe.rot))?;
            poses_engine.push(pe);
            poses_source.push(JoltBodyPose {
                pos: p_src,
                rot: [q_src_wxyz[1], q_src_wxyz[2], q_src_wxyz[3], q_src_wxyz[0]],
            });
        }
        let root_rot_engine = normalize_quat_xyzw(st.root_rot);
        let root_rot_source_wxyz = engine_to_source_rotation(root_rot_engine)?;
        let proj_grav = proj_gravity_from_source_quat_wxyz(root_rot_source_wxyz);
        let mut qpos = [0.0_f32; V3_NUM_JOINTS];
        let mut qvel = [0.0_f32; V3_NUM_JOINTS];
        qpos.copy_from_slice(&st.qpos[..V3_NUM_JOINTS]);
        qvel.copy_from_slice(&st.qvel[..V3_NUM_JOINTS]);

        Ok(GooseBodyFrame {
            body_names: self.body_names[..n].to_vec(),
            poses_engine,
            poses_source,
            root_pos_engine: st.root_pos,
            root_rot_engine,
            root_pos_source: [st.root_pos[0], -st.root_pos[2], st.root_pos[1]],
            root_rot_source_wxyz,
            qpos,
            qvel,
            left_sole_force_n: st.left_sole_force_n,
            right_sole_force_n: st.right_sole_force_n,
            head_beak_force_n: st.head_beak_force_n,
            left_sole_contacts: st.left_sole_contacts,
            right_sole_contacts: st.right_sole_contacts,
            com_height_m,
            up_z: -proj_grav[2],
            sim_time_s,
        })
    }

    /// Collects live C++ FD sensors and `17x11` height scan against an explicit `world` (works for
    /// both single-world [`GooseJoltRuntime`] and nested multi-rate `World_Micro` coordinators).
    pub fn collect_sensors_in_world(
        &self,
        world: &JoltWorld,
        cfg: &GooseJoltConfig,
        sim_time_s: f64,
        extero_valid: f32,
    ) -> Result<
        (
            GooseSensorInput,
            V3System15Sensors,
            [f32; V3_HEIGHT_SCAN_DIM],
            GooseBodyFrame,
        ),
        JoltError,
    > {
        let st = self.read_raw_state()?;
        let root_rot_eng = normalize_quat_xyzw(st.root_rot);
        let root_rot_src_wxyz = engine_to_source_rotation(root_rot_eng)?;
        let proj_grav = proj_gravity_from_source_quat_wxyz(root_rot_src_wxyz);
        let yaw_rad = yaw_from_source_quat_wxyz(root_rot_src_wxyz);

        let ang_vel_body = engine_to_source_vector(st.root_angvel_body);
        let lin_body_eng = rotate_vec_by_quat_conj_xyzw(root_rot_eng, st.root_linvel_world);
        let lin_body_src = engine_to_source_vector(lin_body_eng);

        let scan = world.cast_height_scan_17x11(
            st.root_pos,
            yaw_rad,
            cfg.ray_start_above_root_m,
            cfg.ray_length_m,
            cfg.min_rel_h,
            cfg.max_rel_h,
        )?;
        let floor_y = estimate_floor_y(st.root_pos[1], &scan);
        let com_y = self.whole_body_com_y(&st);
        let com_height_m = (com_y - floor_y) as f32;

        let mut qpos = [0.0_f32; V3_NUM_JOINTS];
        let mut qvel = [0.0_f32; V3_NUM_JOINTS];
        qpos.copy_from_slice(&st.qpos[..V3_NUM_JOINTS]);
        qvel.copy_from_slice(&st.qvel[..V3_NUM_JOINTS]);

        let foot_contact = [
            if st.left_sole_force_n > V3_FOOT_CONTACT_FORCE_THRESHOLD_N {
                1.0
            } else {
                0.0
            },
            if st.right_sole_force_n > V3_FOOT_CONTACT_FORCE_THRESHOLD_N {
                1.0
            } else {
                0.0
            },
        ];

        let sensors = GooseSensorInput {
            proj_grav,
            ang_vel_body,
            qpos,
            qvel,
            foot_contact,
            up_z: -proj_grav[2],
        };
        let s15 = V3System15Sensors {
            com_height_m,
            vel_body_mps: [lin_body_src[0], lin_body_src[1], ang_vel_body[2]],
            hb_force_n: st.head_beak_force_n,
            max_thermal: 0.0,
            positive_power_w: 0.0,
            self_pen_ok: true,
            sim_time_s_override: Some(sim_time_s),
            wall_ts_ms_override: None,
        };
        let actor_scan = if extero_valid > 0.5 {
            scan
        } else {
            [0.0; V3_HEIGHT_SCAN_DIM]
        };
        let frame = self.snapshot_body_frame(&st, com_height_m, sim_time_s)?;
        Ok((sensors, s15, actor_scan, frame))
    }
}

/// Output produced on each 50 Hz policy step of [`GooseJoltRuntime`].
#[derive(Debug, Clone)]
pub struct GooseJoltStepResult {
    pub targets: [f32; V3_NUM_JOINTS],
    pub telemetry: V3Telemetry,
    pub obs: [f32; V3_OBS_DIM],
    pub body_frame: GooseBodyFrame,
    pub height_scan: [f32; V3_HEIGHT_SCAN_DIM],
}

fn estimate_floor_y(root_y: f64, scan: &[f32; V3_HEIGHT_SCAN_DIM]) -> f64 {
    let mean_patch = |ixs: std::ops::Range<usize>, iys: std::ops::Range<usize>| -> Option<f64> {
        let mut sum = 0.0_f64;
        let mut cnt = 0_usize;
        for ix in ixs {
            for iy in iys.clone() {
                let v = scan[ix * V3_HEIGHT_SCAN_NY + iy];
                if v.is_finite() && v > -0.95 {
                    sum += f64::from(v);
                    cnt += 1;
                }
            }
        }
        if cnt > 0 { Some(sum / cnt as f64) } else { None }
    };
    let rel = mean_patch(3..6, 4..7)
        .or_else(|| mean_patch(2..7, 3..8))
        .unwrap_or(-0.016);
    root_y + rel
}

/// Closed-loop Goose V3 runtime coupling `GooseDualPolicyController` (50 Hz) with
/// `GooseJoltArticulation` (100/200/400 Hz Jolt 5.6.0).
pub struct GooseJoltRuntime {
    pub world: JoltWorld,
    pub articulation: GooseJoltArticulation,
    pub controller: GooseDualPolicyController,
    pub config: GooseJoltConfig,
    sim_time_s: f64,
}

impl GooseJoltRuntime {
    /// Builds an isolated Jolt world, spawns Goose from `bundle`, and mounts all policies from `registry`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bundle_and_registry(
        bundle: &GooseBundle,
        registry: &GooseV3PolicyRegistry,
        ort_library: Option<&Path>,
        safety: V3SafetyConfig,
        jolt_cfg: GooseJoltConfig,
        auto_standup_enabled: bool,
        verify_receipt: bool,
        verify_quiet_beak: bool,
    ) -> Result<Self, JoltError> {
        Self::from_bundle_and_registry_with_spawn(
            bundle,
            registry,
            ort_library,
            safety,
            jolt_cfg,
            GooseSpawnSpec::default(),
            auto_standup_enabled,
            verify_receipt,
            verify_quiet_beak,
        )
    }

    /// Builds an isolated Jolt world with explicit [`GooseSpawnSpec`] and mounts all policies from `registry`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bundle_and_registry_with_spawn(
        bundle: &GooseBundle,
        registry: &GooseV3PolicyRegistry,
        ort_library: Option<&Path>,
        safety: V3SafetyConfig,
        jolt_cfg: GooseJoltConfig,
        spawn: GooseSpawnSpec,
        auto_standup_enabled: bool,
        verify_receipt: bool,
        verify_quiet_beak: bool,
    ) -> Result<Self, JoltError> {
        let wcfg = JoltWorldConfig {
            num_worker_threads: 0, // Inline single-thread for ultra-low-latency articulation stepping
            num_velocity_steps: 80,
            num_position_steps: 8,
            penetration_slop: 0.001,
            speculative_contact_dist: 0.004,
            allow_sleeping: false,
            ..JoltWorldConfig::default()
        };
        let mut world = JoltWorld::new(wcfg)?;
        let articulation =
            GooseJoltArticulation::from_bundle_with_spawn(&mut world, bundle, &spawn, &jolt_cfg)?;
        let controller = GooseDualPolicyController::from_registry(
            registry,
            ort_library,
            safety,
            auto_standup_enabled,
            verify_receipt,
            verify_quiet_beak,
        )?;
        Ok(Self {
            world,
            articulation,
            controller,
            config: jolt_cfg,
            sim_time_s: 0.0,
        })
    }

    /// Adds a flat static walkable floor plane centered at `center_xz` with top surface at `top_y`.
    pub fn add_flat_ground(
        &mut self,
        top_y: f64,
        half_extent_xz: f32,
        friction: f32,
    ) -> Result<JoltBodyId, JoltError> {
        let half_y = 0.25_f32;
        let shape = JoltShape::new_box([half_extent_xz, half_y, half_extent_xz], 0.002)?;
        let desc = JoltBodyDesc {
            shape: Some(shape),
            pos: [0.0, top_y - f64::from(half_y), 0.0],
            motion_type: JoltMotionType::Static,
            object_layer: JoltObjectLayer::StaticFloor,
            friction,
            ..JoltBodyDesc::default()
        };
        let id = self.world.create_body(&desc)?;
        self.world.optimize_broadphase();
        Ok(id)
    }

    /// Collects live C++ FD sensors, casts the `17x11` height scan, and builds a read-only [`GooseBodyFrame`].
    pub fn collect_sensors(
        &self,
        extero_valid: f32,
    ) -> Result<
        (
            GooseSensorInput,
            V3System15Sensors,
            [f32; V3_HEIGHT_SCAN_DIM],
            GooseBodyFrame,
        ),
        JoltError,
    > {
        self.articulation.collect_sensors_in_world(
            &self.world,
            &self.config,
            self.sim_time_s,
            extero_valid,
        )
    }

    /// Executes one 50 Hz policy step followed by `micro_hz / policy_hz` Jolt micro-substeps.
    #[allow(clippy::too_many_arguments)]
    pub fn step_velocity_3c(
        &mut self,
        extero_valid: f32,
        vx: f32,
        vy: f32,
        vyaw: f32,
        target_com_height: Option<f32>,
        upper_6dof: [f32; 6],
        mode_override: Option<GooseMode>,
        skill_override: Option<&str>,
        opts: V3StepOptions,
    ) -> Result<GooseJoltStepResult, JoltError> {
        let (sensors, s15, actor_scan, _) = self.collect_sensors(extero_valid)?;
        self.controller.update_system15_sensors(s15);
        let (targets, telemetry, obs) = self.controller.step_velocity_3c(
            &sensors,
            extero_valid,
            Some(&actor_scan),
            vx,
            vy,
            vyaw,
            target_com_height,
            upper_6dof,
            0.0,
            mode_override,
            skill_override,
            opts,
        )?;
        let tau_scale = self.controller.effective_torque_scale();
        self.articulation
            .set_joint_targets_with_torque_scale(&targets, tau_scale)?;

        let substeps = self.config.substeps_per_policy_tick();
        let dt_micro = self.config.dt_micro();
        for _ in 0..substeps {
            self.world.step(dt_micro, 1)?;
        }
        self.sim_time_s += f64::from(dt_micro) * f64::from(substeps);

        let st_after = self.articulation.read_raw_state()?;
        let floor_y_est = st_after.root_pos[1]
            - (self.articulation.whole_body_com_y(&st_after) - f64::from(s15.com_height_m));
        let _ = floor_y_est;
        let com_y_after = self.articulation.whole_body_com_y(&st_after);
        let root_rot_after = normalize_quat_xyzw(st_after.root_rot);
        let yaw_after = engine_to_source_rotation(root_rot_after)
            .map(yaw_from_source_quat_wxyz)
            .unwrap_or(0.0);
        let scan_after = self.world.cast_height_scan_17x11(
            st_after.root_pos,
            yaw_after,
            self.config.ray_start_above_root_m,
            self.config.ray_length_m,
            self.config.min_rel_h,
            self.config.max_rel_h,
        )?;
        let floor_after = estimate_floor_y(st_after.root_pos[1], &scan_after);
        let com_h_after = (com_y_after - floor_after) as f32;
        let body_frame = self.articulation.snapshot_body_frame(
            &st_after,
            com_h_after,
            self.sim_time_s,
        )?;
        Ok(GooseJoltStepResult {
            targets,
            telemetry,
            obs,
            body_frame,
            height_scan: actor_scan,
        })
    }

    /// Current simulated time in seconds.
    #[must_use]
    pub const fn sim_time_s(&self) -> f64 {
        self.sim_time_s
    }
}
