//! Unified Bevy `0.20.1` + Multi-Rate C++ Jolt `5.6.0` interactive sandbox app.
//!
//! Assembles:
//! - `NestedPhysicsCoordinator` (`World_Macro` 50 Hz + `World_Micro` 200 Hz default, or `SingleWorld`)
//! - Goose V0.3R3 (`light`/`heavy`) 4-skill ONNX runtime + 3C + gamepad + `System 1.5` HUD
//! - `384x384` `0.125 m` deformable `TerrainSurface` synced to Jolt (`SetHeights` + P2-P4 `set_soil_grid`)
//! - `19.17 t` tracked bulldozer with live M2 berm-heave cutting and M3 `wgpu 30` GPU XPBD loose grains
//! - `20 t` flatbed test truck with `MoveKinematic` slerp proxy coupling
//! - `3`-color co-mass cargo props promoted into `World_Micro`
//! - `jolt_playground` and `windpass_earthworks` (`2,553` station colliders + teleport presets `1-4`)

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use bevy::{
    app::AppExit,
    asset::RenderAssetUsages,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::view::window::screenshot::{Screenshot, save_to_disk},
    window::PresentMode,
};
use jolt_physics_minigame::{
    GooseCargoKind, GooseJoltArticulation, GooseJoltConfig, GooseSpawnSpec, JoltBodyDesc,
    JoltBodyId, JoltBodyPose, JoltHeightFieldConfig, JoltMassOverride, JoltMotionType,
    JoltObjectLayer, JoltShape, JoltSoilGridConfig, NestedCoordinatorConfig,
    NestedPhysicsCoordinator, PhysicsTopology, check_jolt_abi, ffi::SAI_JOLT_INVALID_BODY,
    spawn_cargo_box,
};
use rendering_minigame::{
    BulldozerVisualPose, CargoVisualEntry, CargoVisualFrame, CargoVisualKind, GooseDebugOverlay,
    GoosePalette, GooseVisualFrame, GooseVisualModel, GooseVisualPlugin, GrainVisualState,
    Pose3dYup, SoilAndVehiclesVisualPlugin, StationExternalCamera, StationScene,
    StationVisualPlugin, TerrainChunkUpdate, TerrainVisualGrid, TruckVisualPose,
    VehicleVisualFrame, default_asset_root, validate_render_asset_root,
};
use robot_minigame::basis::engine_to_source_rotation;
use robot_minigame::goose::{
    GooseBundle, GooseDualPolicyController, GooseMode, GooseV3PolicyRegistry, GooseVariant,
    V3_HEIGHT_SCAN_DIM, V3_HEIGHT_SCAN_NY, V3SafetyConfig, V3StepOptions,
    default_handoff_bundle_root, find_default_ort_dylib, find_default_v3_artifacts_root,
    inspect_artifact_spec, v3_height_scan_points_world, yaw_from_source_quat_wxyz,
};
use soil_gpu_minigame::{
    GrainFeedbackConfig, GrainToolDescriptor, GrainToolKind, SoilGpuConfig, SoilGpuFeedbackState,
    SoilGpuFrameInput, SoilGpuPlugin,
};
use soil_sim_minigame::{
    BladeFrame, BulldozerControls, BulldozerCutController, BulldozerSpec, BulldozerState,
    DirtyRect, GpuGrainState, GrainSpawnOrder, HeavyTruckDriver, HeavyTruckDriverConfig,
    HeavyTruckDriverMode, SoilGridParams, SoilMaterial, StationColliderGeometry,
    TERRAIN_CHUNK_COUNT, TERRAIN_CHUNKS_PER_SIDE, TERRAIN_GRID_SIZE, TERRAIN_ORIGIN_M,
    TerrainSurface, WINDPASS_SPAWN_PRESETS, load_windpass_static_colliders,
};
use task_minigame::unified_hud::{
    ControlMode, UnifiedHudConfig, UnifiedHudPlugin, UnifiedHudState, UnifiedHudTerrainSummary,
};

const DT_MACRO_S: f64 = 0.02; // Unified 50 Hz logic & macro physics step.
const MAX_STEPS_PER_FRAME: u32 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GooseSceneKind {
    JoltPlayground,
    WindpassEarthworks,
}

impl GooseSceneKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::JoltPlayground => "jolt_playground",
            Self::WindpassEarthworks => "windpass_earthworks",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemoCourseMode {
    Ramp,
    Stairs,
    Gaps,
    SprintBrake,
}

#[derive(Debug, Clone)]
pub struct GooseAppConfig {
    pub scene: GooseSceneKind,
    pub variant: GooseVariant,
    pub topology: PhysicsTopology,
    pub gpu_grains: bool,
    pub demo_earthworks: bool,
    pub demo_recovery: bool,
    pub demo_course: Option<DemoCourseMode>,
    pub locomotion_onnx: Option<PathBuf>,
    pub standup_onnx: Option<PathBuf>,
    pub auto_exit_s: Option<f32>,
    pub screenshot: Option<PathBuf>,
    pub record_dir: Option<PathBuf>,
    pub record_fps: f32,
}

fn apply_skill_override(
    registry: &mut GooseV3PolicyRegistry,
    slot: &str,
    path: &Path,
) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!(
            "override ONNX for slot '{slot}' not found: {}",
            path.display()
        ));
    }
    let mut spec = inspect_artifact_spec(slot, path)
        .map_err(|e| format!("failed to inspect override ONNX {}: {e}", path.display()))?;
    spec.source = format!("cli_override:{slot}");
    spec.status = "candidate".to_owned();
    registry.skills.insert(slot.to_owned(), spec.clone());
    match slot {
        "standup" => registry.standup = Some(spec),
        "locomotion" => registry.locomotion = Some(spec),
        "run" => registry.run = Some(spec),
        _ => {}
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CameraMode {
    ChaseFollow,
    FreeOrbit,
    CloseInspection,
}

impl CameraMode {
    fn next(self) -> Self {
        match self {
            Self::ChaseFollow => Self::FreeOrbit,
            Self::FreeOrbit => Self::CloseInspection,
            Self::CloseInspection => Self::ChaseFollow,
        }
    }
}

#[derive(Component)]
struct UnifiedMainCamera;

#[derive(Resource)]
struct JoltAbiFlags(u32);

#[derive(Resource)]
struct AppRuntimeOptions {
    auto_exit_s: Option<f32>,
    screenshot: Option<PathBuf>,
    screenshot_triggered: bool,
    screenshot_done: Arc<AtomicBool>,
    screenshot_sent_at_s: Option<f64>,
    record_dir: Option<PathBuf>,
    record_fps: f32,
    record_dir_created: bool,
    record_in_flight: Arc<AtomicBool>,
    record_sent_at_s: Option<f64>,
    record_frame_idx: u32,
    next_record_sim_s: f64,
    elapsed_wall_s: f64,
    rendered_frames: u32,
    frame_dts_ms: Vec<f32>,
    perf_printed: bool,
}

#[derive(Resource)]
struct CameraRig {
    mode: CameraMode,
    yaw: f32,
    pitch: f32,
    distance: f32,
    orbit_target: Vec3,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self {
            mode: CameraMode::ChaseFollow,
            yaw: 0.72,
            pitch: 0.30,
            distance: 2.85,
            orbit_target: Vec3::new(0.0, 0.35, 0.0),
        }
    }
}

struct TruckBodies {
    chassis: JoltBodyId,
    deck: JoltBodyId,
    wheels: [JoltBodyId; 4],
    driver: HeavyTruckDriver,
    lane_dir: f32,
}

const TRUCK_LANE_Z: f64 = -19.5;
const TRUCK_LANE_MIN_X: f64 = -10.0;
const TRUCK_LANE_MAX_X: f64 = 10.0;

#[derive(Debug, Clone, Copy)]
struct CourseBoxSpec {
    name: &'static str,
    center: [f32; 3],
    half_extents: [f32; 3],
    layer: JoltObjectLayer,
    color_srgb: [f32; 3],
    roughness: f32,
}

#[derive(Debug, Clone, Copy)]
struct CourseWedgeSpec {
    name: &'static str,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z_center: f32,
    width: f32,
    color_srgb: [f32; 3],
    roughness: f32,
}

struct PlaygroundCourseSpec {
    boxes: Vec<CourseBoxSpec>,
    wedges: Vec<CourseWedgeSpec>,
}

fn build_jolt_playground_course() -> PlaygroundCourseSpec {
    let mut boxes = Vec::new();
    let mut wedges = Vec::new();

    // 1. 15 deg Ramp (x in [+2.5, +9.9], z = -3.5, width = 2.4 m -> z in [-4.7, -2.3]).
    const RAMP_Z: f32 = -3.5;
    const RAMP_W: f32 = 2.4;
    const RAMP_SPAN_X: f32 = 2.6;
    let ramp_crest = RAMP_SPAN_X * 15.0_f32.to_radians().tan(); // ~0.6967 m
    wedges.push(CourseWedgeSpec {
        name: "course/ramp_15deg_up",
        x0: 2.5,
        x1: 2.5 + RAMP_SPAN_X,
        y0: 0.0,
        y1: ramp_crest,
        z_center: RAMP_Z,
        width: RAMP_W,
        color_srgb: [0.34, 0.56, 0.72],
        roughness: 0.78,
    });
    boxes.push(CourseBoxSpec {
        name: "course/ramp_15deg_plateau",
        center: [6.2, ramp_crest * 0.5, RAMP_Z],
        half_extents: [1.1, ramp_crest * 0.5, RAMP_W * 0.5],
        layer: JoltObjectLayer::StaticFloor,
        color_srgb: [0.28, 0.49, 0.66],
        roughness: 0.76,
    });
    wedges.push(CourseWedgeSpec {
        name: "course/ramp_15deg_down",
        x0: 7.3,
        x1: 7.3 + RAMP_SPAN_X,
        y0: ramp_crest,
        y1: 0.0,
        z_center: RAMP_Z,
        width: RAMP_W,
        color_srgb: [0.34, 0.56, 0.72],
        roughness: 0.78,
    });

    // 2. 4-Step Stairs (x in [+2.50, +6.46], z = 0.0, width = 2.2 m -> z in [-1.1, +1.1]).
    //    4 ascending risers (8, 9, 10, 11 cm => total +0.38 m), tread 0.36 m, 1.8 m top landing, 4 descending risers.
    const STAIR_Z: f32 = 0.0;
    const STAIR_HZ: f32 = 1.1;
    const TREAD: f32 = 0.36;
    const LANDING_LEN: f32 = 1.80;
    let stair_slices: [(&'static str, f32, f32, f32, [f32; 3]); 7] = [
        ("course/stairs_up_1", 2.50, 2.50 + TREAD, 0.08, [0.80, 0.76, 0.68]),
        ("course/stairs_up_2", 2.50 + TREAD, 2.50 + 2.0 * TREAD, 0.17, [0.76, 0.72, 0.64]),
        ("course/stairs_up_3", 2.50 + 2.0 * TREAD, 2.50 + 3.0 * TREAD, 0.27, [0.72, 0.68, 0.60]),
        (
            "course/stairs_landing",
            2.50 + 3.0 * TREAD,
            2.50 + 3.0 * TREAD + LANDING_LEN,
            0.38,
            [0.86, 0.64, 0.22],
        ),
        (
            "course/stairs_down_1",
            2.50 + 3.0 * TREAD + LANDING_LEN,
            2.50 + 4.0 * TREAD + LANDING_LEN,
            0.27,
            [0.72, 0.68, 0.60],
        ),
        (
            "course/stairs_down_2",
            2.50 + 4.0 * TREAD + LANDING_LEN,
            2.50 + 5.0 * TREAD + LANDING_LEN,
            0.17,
            [0.76, 0.72, 0.64],
        ),
        (
            "course/stairs_down_3",
            2.50 + 5.0 * TREAD + LANDING_LEN,
            2.50 + 6.0 * TREAD + LANDING_LEN,
            0.08,
            [0.80, 0.76, 0.68],
        ),
    ];
    for (name, x0, x1, h, color_srgb) in stair_slices {
        boxes.push(CourseBoxSpec {
            name,
            center: [0.5 * (x0 + x1), 0.5 * h, STAIR_Z],
            half_extents: [0.5 * (x1 - x0), 0.5 * h, STAIR_HZ],
            layer: JoltObjectLayer::StaticFloor,
            color_srgb,
            roughness: 0.84,
        });
    }

    // 3. Gap Bridges (x in [+2.50, +10.35], z = +3.0, width = 1.8 m -> z in [+2.1, +3.9]).
    //    0.45 m tall platforms, exact 10 deg entry/exit ramps, 0.15 m gap + 0.20 m gap void.
    const GAP_Z: f32 = 3.0;
    const GAP_W: f32 = 1.8;
    const GAP_H: f32 = 0.45;
    let gap_ramp_dx = GAP_H / 10.0_f32.to_radians().tan(); // 2.552 m
    let b1_x0 = 2.50 + gap_ramp_dx;
    let b1_x1 = b1_x0 + 0.80;
    let b2_x0 = b1_x1 + 0.15; // 15 cm gap void
    let b2_x1 = b2_x0 + 0.80;
    let b3_x0 = b2_x1 + 0.20; // 20 cm gap void
    let b3_x1 = b3_x0 + 0.80;
    wedges.push(CourseWedgeSpec {
        name: "course/gap_bridge_entry_10deg",
        x0: 2.50,
        x1: b1_x0,
        y0: 0.0,
        y1: GAP_H,
        z_center: GAP_Z,
        width: GAP_W,
        color_srgb: [0.90, 0.56, 0.20],
        roughness: 0.72,
    });
    for (name, x0, x1) in [
        ("course/gap_bridge_slab_1", b1_x0, b1_x1),
        ("course/gap_bridge_slab_2", b2_x0, b2_x1),
        ("course/gap_bridge_slab_3", b3_x0, b3_x1),
    ] {
        boxes.push(CourseBoxSpec {
            name,
            center: [0.5 * (x0 + x1), 0.5 * GAP_H, GAP_Z],
            half_extents: [0.5 * (x1 - x0), 0.5 * GAP_H, GAP_W * 0.5],
            layer: JoltObjectLayer::StaticFloor,
            color_srgb: [0.92, 0.62, 0.24],
            roughness: 0.70,
        });
    }
    wedges.push(CourseWedgeSpec {
        name: "course/gap_bridge_exit_10deg",
        x0: b3_x1,
        x1: b3_x1 + gap_ramp_dx,
        y0: GAP_H,
        y1: 0.0,
        z_center: GAP_Z,
        width: GAP_W,
        color_srgb: [0.90, 0.56, 0.20],
        roughness: 0.72,
    });

    // 4. Rough Cobbles Strip (x in [-6.5, -2.0], z in [-3.7, -1.3], 4.5 m x 2.4 m).
    //    Staggered 2.5-5.0 cm cobble blocks across deterministic grid.
    const COB_COLS: usize = 12;
    const COB_ROWS: usize = 6;
    let dx_cell = 4.5 / (COB_COLS as f32);
    let dz_cell = 2.4 / (COB_ROWS as f32);
    let mut seed = 0xC0B8_1E57_9E37_79B9_u64;
    let mut next_u = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32) / ((1u64 << 24) as f32)
    };
    for r in 0..COB_ROWS {
        let row_stagger = if r % 2 == 1 { 0.22 * dx_cell } else { -0.05 * dx_cell };
        let cz = -3.7 + ((r as f32) + 0.5) * dz_cell;
        for c in 0..COB_COLS {
            let cx = (-6.5 + ((c as f32) + 0.5) * dx_cell + row_stagger).clamp(-6.34, -2.16);
            let h = 0.025 + next_u() * 0.025; // [2.5 cm, 5.0 cm]
            let hx = 0.13 + next_u() * 0.025;
            let hz = 0.135 + next_u() * 0.025;
            let shade = 0.50 + next_u() * 0.18;
            boxes.push(CourseBoxSpec {
                name: "course/cobble",
                center: [cx, 0.5 * h, cz],
                half_extents: [hx, 0.5 * h, hz],
                layer: JoltObjectLayer::StaticFloor,
                color_srgb: [shade + 0.04, shade + 0.01, shade - 0.03],
                roughness: 0.90,
            });
        }
    }

    // 5. Overhead lintel over the Open Sprint lane (x in [-8.0, +10.0], z in [-8.5, -5.5])
    //    to exercise JoltObjectLayer::Overhang filtering on 17x11 rays without obstructing obstacles.
    boxes.push(CourseBoxSpec {
        name: "course/sprint_overhang_beam",
        center: [2.2, 0.92, -7.0],
        half_extents: [0.35, 0.05, 1.40],
        layer: JoltObjectLayer::Overhang,
        color_srgb: [0.24, 0.45, 0.62],
        roughness: 0.60,
    });

    PlaygroundCourseSpec { boxes, wedges }
}

fn wedge_vertices_yup(w: CourseWedgeSpec) -> [[f32; 3]; 6] {
    let z0 = w.z_center - w.width * 0.5;
    let z1 = w.z_center + w.width * 0.5;
    if w.y1 >= w.y0 {
        [
            [w.x0, 0.0, z0],  // 0: low-left
            [w.x1, 0.0, z0],  // 1: high-bot-left
            [w.x1, 0.0, z1],  // 2: high-bot-right
            [w.x0, 0.0, z1],  // 3: low-right
            [w.x1, w.y1, z0], // 4: high-top-left
            [w.x1, w.y1, z1], // 5: high-top-right
        ]
    } else {
        [
            [w.x0, 0.0, z0],  // 0: high-bot-left
            [w.x1, 0.0, z0],  // 1: low-left
            [w.x1, 0.0, z1],  // 2: low-right
            [w.x0, 0.0, z1],  // 3: high-bot-right
            [w.x0, w.y0, z0], // 4: high-top-left
            [w.x0, w.y0, z1], // 5: high-top-right
        ]
    }
}

fn wedge_indices_ccw(w: CourseWedgeSpec) -> [u32; 24] {
    if w.y1 >= w.y0 {
        [
            0, 1, 2, 0, 2, 3, // bottom (-Y)
            0, 5, 4, 0, 3, 5, // ramp slope (-X, +Y)
            1, 4, 5, 1, 5, 2, // high back wall (+X)
            0, 4, 1, // -Z triangle
            3, 2, 5, // +Z triangle
        ]
    } else {
        [
            0, 1, 2, 0, 2, 3, // bottom (-Y)
            4, 5, 2, 4, 2, 1, // ramp slope (+X, +Y)
            0, 3, 5, 0, 5, 4, // high back wall (-X)
            0, 4, 1, // -Z triangle
            3, 2, 5, // +Z triangle
        ]
    }
}

fn build_wedge_mesh(w: CourseWedgeSpec) -> Mesh {
    let verts = wedge_vertices_yup(w);
    let idx = wedge_indices_ccw(w);
    let mut positions = Vec::with_capacity(idx.len());
    let mut normals = Vec::with_capacity(idx.len());
    let mut tri_indices = Vec::with_capacity(idx.len());
    for chunk in idx.chunks_exact(3) {
        let p0 = Vec3::from_array(verts[chunk[0] as usize]);
        let p1 = Vec3::from_array(verts[chunk[1] as usize]);
        let p2 = Vec3::from_array(verts[chunk[2] as usize]);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero().to_array();
        let base = positions.len() as u32;
        positions.push(p0.to_array());
        positions.push(p1.to_array());
        positions.push(p2.to_array());
        normals.push(n);
        normals.push(n);
        normals.push(n);
        tri_indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_indices(Indices::U32(tri_indices));
    mesh
}

struct CargoBodyRef {
    id: u64,
    kind: CargoVisualKind,
    body_id: JoltBodyId,
    in_micro_world: bool,
}

struct SimWorldState {
    scene: GooseSceneKind,
    variant: GooseVariant,
    topology: PhysicsTopology,
    bundle_root: PathBuf,
    registry: GooseV3PolicyRegistry,
    ort_path: Option<PathBuf>,
    jolt_cfg: GooseJoltConfig,
    coord: NestedPhysicsCoordinator,
    goose: GooseJoltArticulation,
    controller: GooseDualPolicyController,
    surface: TerrainSurface,
    soil_params: SoilGridParams,
    hf_shape: JoltShape,
    hf_macro_id: JoltBodyId,
    hf_micro_id: Option<JoltBodyId>,
    dozer_spec: BulldozerSpec,
    dozer: BulldozerState,
    dozer_cut: BulldozerCutController,
    truck: Option<TruckBodies>,
    cargo: Vec<CargoBodyRef>,
    // Runtime interactive state
    paused: bool,
    control_mode: ControlMode,
    extero_perceptive: bool,
    crouch_latched: bool,
    stand_hold_latched: bool,
    grab_latched: bool,
    upper_6dof: [f32; 6],
    sim_time_s: f64,
    accumulator_s: f64,
    last_macro_ms: f32,
    last_micro_ms: f32,
    fps_ema: f32,
    last_skill: String,
    last_gait: String,
    last_speed_mps: f32,
    last_up_z: f32,
    last_com_h_m: f32,
    last_terrain: UnifiedHudTerrainSummary,
    last_goal_status: String,
    last_derate: String,
    last_all_safe: bool,
    last_standup_retry_count: u32,
    last_unstick_reflex_active: bool,
    last_scan_hits: Vec<([f32; 3], f32)>,
    last_foot_forces: [f32; 2],
    // Two-frame snapshot interpolation
    prev_goose_poses: Vec<Pose3dYup>,
    curr_goose_poses: Vec<Pose3dYup>,
    prev_dozer: BulldozerVisualPose,
    curr_dozer: BulldozerVisualPose,
    prev_truck: Option<TruckVisualPose>,
    curr_truck: Option<TruckVisualPose>,
    terrain_initial_queued: bool,
    // M3 wgpu 30 GPU XPBD loose grains coupling
    gpu_grains: bool,
    gpu_grain_capacity: u32,
    gpu_next_slot: u32,
    gpu_hf_dirty: bool,
    gpu_clear_spawns: bool,
    pending_gpu_spawns: Vec<(u32, Vec<GpuGrainState>)>,
    pending_gpu_tools: Option<Vec<GrainToolDescriptor>>,
    foot_body_indices: [Option<usize>; 2],
    prev_foot_pos: [[f32; 3]; 2],
    robot_mass_kg: f32,
    last_gpu_awake_grains: u32,
    last_gpu_deposits: u64,
    total_gpu_spawned: u64,
    last_gpu_blade_force_n: [f32; 3],
    last_gpu_foot_clamped: bool,
    demo_earthworks: bool,
    demo_recovery: bool,
    demo_course: Option<DemoCourseMode>,
    demo_knockdown_fired: bool,
    goose_start_x: f32,
    macro_ms_sum: f64,
    micro_ms_sum: f64,
    step_count: u64,
}

impl SimWorldState {
    fn build(
        scene: GooseSceneKind,
        variant: GooseVariant,
        topology: PhysicsTopology,
        gpu_grains: bool,
        demo_earthworks: bool,
        demo_recovery: bool,
        demo_course: Option<DemoCourseMode>,
        spawn_override: Option<[f64; 3]>,
        bundle_root: PathBuf,
        registry: GooseV3PolicyRegistry,
        ort_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        let jolt_cfg = GooseJoltConfig::default();
        let coord_cfg = NestedCoordinatorConfig {
            topology,
            macro_hz: 50,
            micro_hz: 200,
            macro_worker_threads: 2,
            micro_worker_threads: 0,
            co_mass_promotion_ratio: 5.0,
        };
        let mut coord = NestedPhysicsCoordinator::new(coord_cfg)
            .map_err(|e| format!("failed to create NestedPhysicsCoordinator: {e}"))?;

        let mut surface = match scene {
            GooseSceneKind::JoltPlayground => TerrainSurface::new_playground_yard(SoilMaterial::Dirt),
            GooseSceneKind::WindpassEarthworks => TerrainSurface::new_flat(SoilMaterial::Dirt),
        };
        if scene == GooseSceneKind::WindpassEarthworks {
            let _ = surface.sculpt_ramp(-4.5, -16.0, 2.5, -16.0, 3.0, 0.55, SoilMaterial::Gravel);
            let _ = surface.sculpt_trench(6.0, -14.0, 10.0, -14.0, 1.8, 0.25);
        }

        // Heightfield aligned 1:1 with soil_sim::TerrainSurface cell centers.
        let hf_offset = TERRAIN_ORIGIN_M + 0.5 * soil_sim_minigame::TERRAIN_CELL_SIZE_M;
        let hf_cfg = JoltHeightFieldConfig {
            samples: surface.heights().to_vec(),
            sample_count: TERRAIN_GRID_SIZE as u32,
            offset: [hf_offset, 0.0, hf_offset],
            scale: [
                soil_sim_minigame::TERRAIN_CELL_SIZE_M,
                1.0,
                soil_sim_minigame::TERRAIN_CELL_SIZE_M,
            ],
            min_height_value: -6.0,
            max_height_value: 12.0,
            block_size: 4,
            bits_per_sample: 16,
            active_edge_cos_angle: 0.996_195,
        };
        let hf_shape = JoltShape::new_heightfield(&hf_cfg)
            .map_err(|e| format!("failed to create Jolt heightfield: {e}"))?;
        let terrain_y_offset = match scene {
            GooseSceneKind::JoltPlayground => 0.0,
            GooseSceneKind::WindpassEarthworks => -0.02, // slightly below station slabs to prevent z-fighting
        };
        let hf_macro_id = coord
            .macro_world
            .create_body(&JoltBodyDesc {
                shape: Some(hf_shape.clone()),
                pos: [0.0, terrain_y_offset, 0.0],
                motion_type: JoltMotionType::Static,
                object_layer: JoltObjectLayer::DynamicTerrain,
                friction: 0.72,
                ..JoltBodyDesc::default()
            })
            .map_err(|e| format!("failed to attach terrain to macro world: {e}"))?;

        let hf_micro_id = if let Some(micro) = coord.micro_world.as_mut() {
            Some(
                micro
                    .create_body(&JoltBodyDesc {
                        shape: Some(hf_shape.clone()),
                        pos: [0.0, terrain_y_offset, 0.0],
                        motion_type: JoltMotionType::Static,
                        object_layer: JoltObjectLayer::DynamicTerrain,
                        friction: 0.72,
                        ..JoltBodyDesc::default()
                    })
                    .map_err(|e| format!("failed to attach terrain to micro world: {e}"))?,
            )
        } else {
            None
        };

        let soil_params = surface.pack_soil_grid_params();
        apply_soil_grid_to_world(&mut coord.macro_world, hf_macro_id, &soil_params)?;
        if let (Some(micro), Some(mid)) = (coord.micro_world.as_mut(), hf_micro_id) {
            apply_soil_grid_to_world(micro, mid, &soil_params)?;
        }

        // Scene-specific fixtures & Windpass 2,553 colliders.
        let goose_origin_offset = match scene {
            GooseSceneKind::JoltPlayground => {
                // 5-in-1 Live Obstacle Proving Course (identical StaticFloor/Overhang geometry for physics & 17x11 scan).
                let course = build_jolt_playground_course();
                for b in &course.boxes {
                    let shape =
                        JoltShape::new_box(b.half_extents, 0.002).map_err(|e| e.to_string())?;
                    let desc = JoltBodyDesc {
                        shape: Some(shape.clone()),
                        pos: [b.center[0] as f64, b.center[1] as f64, b.center[2] as f64],
                        motion_type: JoltMotionType::Static,
                        object_layer: b.layer,
                        friction: 0.72,
                        ..JoltBodyDesc::default()
                    };
                    coord
                        .macro_world
                        .create_body(&desc)
                        .map_err(|e| e.to_string())?;
                    if let Some(micro) = coord.micro_world.as_mut() {
                        micro
                            .create_body(&JoltBodyDesc {
                                shape: Some(shape),
                                ..desc
                            })
                            .map_err(|e| e.to_string())?;
                    }
                }
                for w in &course.wedges {
                    let verts = wedge_vertices_yup(*w);
                    let flat: Vec<f32> = verts.iter().flatten().copied().collect();
                    let shape =
                        JoltShape::new_convex_hull(&flat, 0.002).map_err(|e| e.to_string())?;
                    let desc = JoltBodyDesc {
                        shape: Some(shape.clone()),
                        pos: [0.0, 0.0, 0.0],
                        motion_type: JoltMotionType::Static,
                        object_layer: JoltObjectLayer::StaticFloor,
                        friction: 0.72,
                        ..JoltBodyDesc::default()
                    };
                    coord
                        .macro_world
                        .create_body(&desc)
                        .map_err(|e| e.to_string())?;
                    if let Some(micro) = coord.micro_world.as_mut() {
                        micro
                            .create_body(&JoltBodyDesc {
                                shape: Some(shape),
                                ..desc
                            })
                            .map_err(|e| e.to_string())?;
                    }
                }
                match demo_course {
                    Some(DemoCourseMode::Ramp) => [1.10, 0.005, -3.5],
                    Some(DemoCourseMode::Stairs) => [1.10, 0.005, 0.0],
                    Some(DemoCourseMode::Gaps) => [5.22, 0.455, 3.0],
                    Some(DemoCourseMode::SprintBrake) => [-2.0, 0.005, -12.5],
                    None => [0.0, 0.005, 0.0],
                }
            }
            GooseSceneKind::WindpassEarthworks => {
                let asset_root = validate_render_asset_root(&default_asset_root())?;
                let colliders = load_windpass_static_colliders(&asset_root)
                    .map_err(|e| format!("failed to extract Windpass colliders: {e}"))?;
                for c in &colliders {
                    let shape = match &c.geometry {
                        StationColliderGeometry::Box { half_extents } => {
                            JoltShape::new_box(*half_extents, 0.005)
                        }
                        StationColliderGeometry::ConvexHull { vertices } => {
                            let flat: Vec<f32> = vertices.iter().flatten().copied().collect();
                            JoltShape::new_convex_hull(&flat, 0.005)
                        }
                        StationColliderGeometry::TriangleMesh { vertices, indices } => {
                            let flat_v: Vec<f32> = vertices.iter().flatten().copied().collect();
                            let flat_i: Vec<u32> = indices.iter().flatten().copied().collect();
                            JoltShape::new_mesh(&flat_v, &flat_i)
                        }
                    };
                    let Ok(shape) = shape else {
                        continue;
                    };
                    let layer = match c.layer.jolt_layer_index() {
                        2 => JoltObjectLayer::Overhang,
                        _ => JoltObjectLayer::StaticFloor,
                    };
                    let desc = JoltBodyDesc {
                        shape: Some(shape.clone()),
                        pos: [c.position[0] as f64, c.position[1] as f64, c.position[2] as f64],
                        rot: c.rotation,
                        motion_type: JoltMotionType::Static,
                        object_layer: layer,
                        friction: 0.72,
                        ..JoltBodyDesc::default()
                    };
                    let _ = coord.macro_world.create_body(&desc);
                    if let Some(micro) = coord.micro_world.as_mut() {
                        let _ = micro.create_body(&JoltBodyDesc {
                            shape: Some(shape),
                            ..desc
                        });
                    }
                }
                let p = WINDPASS_SPAWN_PRESETS[0].position;
                [f64::from(p[0]), f64::from(p[1]) + 0.015, f64::from(p[2])]
            }
        };
        let goose_origin_offset = spawn_override.unwrap_or(goose_origin_offset);

        // 20t flatbed truck (only in jolt_playground) — outer perimeter lane strictly outside course & dozer.
        let truck = if scene == GooseSceneKind::JoltPlayground {
            Some(spawn_20t_truck(&mut coord, &surface)?)
        } else {
            None
        };

        // Load Goose bundle + V3 4-skill controller.
        let bundle = GooseBundle::load_from_bundle_root(&bundle_root, variant)
            .map_err(|e| format!("failed to load Goose bundle ({variant:?}): {e}"))?;
        let robot_mass = bundle.total_mass_kg() as f32;
        let foot_body_indices = find_foot_body_indices(&bundle);
        let spawn = GooseSpawnSpec {
            root_offset_engine: goose_origin_offset,
            ..GooseSpawnSpec::default()
        };
        let goose = GooseJoltArticulation::from_bundle_with_spawn(
            coord.robot_world_mut(),
            &bundle,
            &spawn,
            &jolt_cfg,
        )
        .map_err(|e| format!("failed to spawn Goose in Jolt: {e}"))?;
        let controller = GooseDualPolicyController::from_registry(
            &registry,
            ort_path.as_deref(),
            V3SafetyConfig::default(),
            true,
            true,
            true,
        )
        .map_err(|e| format!("failed to initialize Goose 4-skill ONNX controller: {e}"))?;

        // 3-color co-mass cargo props promoted into World_Micro (`m_obj <= 5 * m_robot`).
        let mut cargo = Vec::new();
        let cargo_spots = if demo_course.is_some() {
            [
                (1u64, GooseCargoKind::Standard, CargoVisualKind::Standard, [-1.6, 0.06, 1.5]),
                (2u64, GooseCargoKind::Blue, CargoVisualKind::Blue, [-2.0, 0.06, 1.8]),
                (3u64, GooseCargoKind::Red, CargoVisualKind::Red, [-1.6, 0.06, 2.1]),
            ]
        } else {
            [
                (1u64, GooseCargoKind::Standard, CargoVisualKind::Standard, [0.95, 0.06, 0.20]),
                (2u64, GooseCargoKind::Blue, CargoVisualKind::Blue, [0.60, 0.06, 0.62]),
                (3u64, GooseCargoKind::Red, CargoVisualKind::Red, [1.20, 0.06, 0.52]),
            ]
        };
        for (id, jkind, vkind, rel) in cargo_spots {
            let pos = if demo_course.is_some() {
                rel
            } else {
                [
                    goose_origin_offset[0] + rel[0],
                    goose_origin_offset[1] + rel[1],
                    goose_origin_offset[2] + rel[2],
                ]
            };
            let (macro_id, shape) = spawn_cargo_box(
                &mut coord.macro_world,
                jkind,
                pos,
                [0.0, 0.0, 0.0, 1.0],
            )
            .map_err(|e| format!("failed to spawn cargo {id}: {e}"))?;
            let promoted = coord
                .promote_cargo_to_micro(
                    macro_id,
                    &shape,
                    jkind.mass_kg(),
                    robot_mass,
                    0.78,
                    0.0,
                )
                .map_err(|e| format!("cargo promote failed: {e}"))?;
            let (body_id, in_micro_world) = if let Some(mid) = promoted {
                (mid, coord.micro_world.is_some())
            } else {
                (macro_id, false)
            };
            cargo.push(CargoBodyRef {
                id,
                kind: vkind,
                body_id,
                in_micro_world,
            });
        }

        coord.macro_world.optimize_broadphase();
        if let Some(micro) = coord.micro_world.as_mut() {
            micro.optimize_broadphase();
        }

        // Bulldozer positioned cleanly in the Live Earthworks Zone (z in [+5.0, +10.5], facing +X).
        let dozer_spec = BulldozerSpec::default();
        let (dozer_pos_xz, dozer_yaw) = match (scene, demo_earthworks) {
            (GooseSceneKind::JoltPlayground, true) => ([-4.5, 7.6], -std::f32::consts::FRAC_PI_2),
            (GooseSceneKind::JoltPlayground, false) => ([-4.0, 7.6], -std::f32::consts::FRAC_PI_2),
            (GooseSceneKind::WindpassEarthworks, _) => ([0.0, -10.5], -0.35),
        };
        let dozer_gy = surface.sample_height_at(dozer_pos_xz[0], dozer_pos_xz[1]);
        let dozer = BulldozerState::spawn_at(dozer_pos_xz, dozer_gy, dozer_yaw, &dozer_spec);
        let init_dozer_pose = bulldozer_visual_pose(&dozer, &dozer_spec);

        let st0 = goose.read_raw_state().map_err(|e| e.to_string())?;
        let init_goose_poses = extract_goose_poses(&st0);
        let init_foot_pos = [
            foot_body_indices[0]
                .and_then(|i| init_goose_poses.get(i))
                .map_or([0.0; 3], |p| p.translation),
            foot_body_indices[1]
                .and_then(|i| init_goose_poses.get(i))
                .map_or([0.0; 3], |p| p.translation),
        ];
        let init_truck = truck.as_ref().and_then(|t| read_truck_pose(&coord.macro_world, t));
        let gpu_grain_capacity = SoilGpuConfig::default().grain_capacity;

        let goose_start_x = init_goose_poses.first().map_or(0.0, |p| p.translation[0]);
        Ok(Self {
            scene,
            variant,
            topology,
            bundle_root,
            registry,
            ort_path,
            jolt_cfg,
            coord,
            goose,
            controller,
            surface,
            soil_params,
            hf_shape,
            hf_macro_id,
            hf_micro_id,
            dozer_spec,
            dozer,
            dozer_cut: BulldozerCutController::new(),
            truck,
            cargo,
            paused: false,
            control_mode: ControlMode::Goose3C,
            extero_perceptive: true,
            crouch_latched: false,
            stand_hold_latched: true,
            grab_latched: false,
            upper_6dof: [0.0; 6],
            sim_time_s: 0.0,
            accumulator_s: 0.0,
            last_macro_ms: 0.0,
            last_micro_ms: 0.0,
            fps_ema: 60.0,
            last_skill: "locomotion".into(),
            last_gait: "STAND_HOLD".into(),
            last_speed_mps: 0.0,
            last_up_z: 1.0,
            last_com_h_m: 0.32,
            last_terrain: UnifiedHudTerrainSummary::default(),
            last_goal_status: "idle".into(),
            last_derate: "nominal".into(),
            last_all_safe: true,
            last_standup_retry_count: 0,
            last_unstick_reflex_active: false,
            last_scan_hits: Vec::new(),
            last_foot_forces: [0.0, 0.0],
            prev_goose_poses: init_goose_poses.clone(),
            curr_goose_poses: init_goose_poses,
            prev_dozer: init_dozer_pose,
            curr_dozer: init_dozer_pose,
            prev_truck: init_truck,
            curr_truck: init_truck,
            terrain_initial_queued: false,
            gpu_grains,
            gpu_grain_capacity,
            gpu_next_slot: 0,
            gpu_hf_dirty: gpu_grains,
            gpu_clear_spawns: false,
            pending_gpu_spawns: Vec::new(),
            pending_gpu_tools: None,
            foot_body_indices,
            prev_foot_pos: init_foot_pos,
            robot_mass_kg: robot_mass,
            last_gpu_awake_grains: 0,
            last_gpu_deposits: 0,
            total_gpu_spawned: 0,
            last_gpu_blade_force_n: [0.0; 3],
            last_gpu_foot_clamped: false,
            demo_earthworks,
            demo_recovery,
            demo_course,
            demo_knockdown_fired: false,
            goose_start_x,
            macro_ms_sum: 0.0,
            micro_ms_sum: 0.0,
            step_count: 0,
        })
    }

    fn sync_dirty_rect_to_jolt(&mut self, rect: DirtyRect) {
        if self.gpu_grains {
            self.gpu_hf_dirty = true;
        }
        if let Ok(sub_h) = self.surface.extract_height_subrect(rect) {
            let _ = self.hf_shape.heightfield_set_heights(
                rect.x as u32,
                rect.z as u32,
                rect.w as u32,
                rect.h as u32,
                &sub_h,
                rect.w as i32,
            );
            self.coord
                .macro_world
                .notify_shape_changed(self.hf_macro_id, false, false);
            if let (Some(micro), Some(mid)) = (self.coord.micro_world.as_mut(), self.hf_micro_id) {
                micro.notify_shape_changed(mid, false, false);
            }
        }
        let _ = self
            .surface
            .update_soil_grid_params_rect(rect, &mut self.soil_params);
        let _ = apply_soil_grid_to_world(&mut self.coord.macro_world, self.hf_macro_id, &self.soil_params);
        if let (Some(micro), Some(mid)) = (self.coord.micro_world.as_mut(), self.hf_micro_id) {
            let _ = apply_soil_grid_to_world(micro, mid, &self.soil_params);
        }
    }

    fn step_once(
        &mut self,
        vx: f32,
        vy: f32,
        vyaw: f32,
        sprint: bool,
        dozer_ctrl: BulldozerControls,
    ) {
        self.prev_goose_poses = self.curr_goose_poses.clone();
        self.prev_dozer = self.curr_dozer;
        self.prev_truck = self.curr_truck;

        let t_macro0 = Instant::now();
        // 1. Update bulldozer kinematic pose & terrain cutting (M3 GPU XPBD grains or M2 berm heave).
        let prev_blade = self.dozer.blade_frame(&self.dozer_spec);
        let prev_blade_rot = blade_rotation_quat(&self.dozer);
        self.dozer
            .advance(dozer_ctrl, DT_MACRO_S as f32, &self.dozer_spec);
        let gy = self
            .surface
            .sample_height_at(self.dozer.pos_world[0], self.dozer.pos_world[2]);
        self.dozer.pos_world[1] += (gy + self.dozer_spec.chassis_base_height_m - self.dozer.pos_world[1]) * 0.25;
        let curr_blade = self.dozer.blade_frame(&self.dozer_spec);
        let curr_blade_rot = blade_rotation_quat(&self.dozer);
        let cut_rep = self.dozer_cut.step_cut(
            &mut self.surface,
            &prev_blade,
            &curr_blade,
            &self.dozer_spec,
            self.gpu_grains,
            DT_MACRO_S as f32,
        );
        if let Some(rect) = cut_rep.dirty_rect {
            self.sync_dirty_rect_to_jolt(rect);
        }
        if self.gpu_grains && !cut_rep.spawn_orders.is_empty() {
            self.total_gpu_spawned += cut_rep.spawn_orders.len() as u64;
            self.queue_gpu_spawn_orders(&cut_rep.spawn_orders);
        }
        if let Ok(flow) = self.surface.step_soil_flow_and_compaction(DT_MACRO_S as f32) {
            for rect in flow.dirty_rects {
                self.sync_dirty_rect_to_jolt(rect);
            }
        }

        // 2. Drive 20t flatbed truck along outer north perimeter lane (z = -19.5, x in [-10, +10]),
        //    strictly outside the obstacle course & bulldozer zone (x in [-10, +16], z in [-10, +14]).
        if let Some(truck) = self.truck.as_mut() {
            if let Ok(pose) = self.coord.macro_world.body_pose(truck.chassis)
                && let Ok((linvel, angvel)) = self.coord.macro_world.body_velocity(truck.chassis)
            {
                if pose.pos[0] >= TRUCK_LANE_MAX_X {
                    truck.lane_dir = -1.0;
                } else if pose.pos[0] <= TRUCK_LANE_MIN_X {
                    truck.lane_dir = 1.0;
                }
                let cmd = truck.driver.step(DT_MACRO_S as f32, pose.rot, [
                    linvel[0] * truck.lane_dir,
                    linvel[1],
                    linvel[2],
                ]);
                let dt_f = DT_MACRO_S as f32;
                let fx = cmd.drive_force_world_n[0].abs().max(2_500.0) * truck.lane_dir;
                let target_vx = 1.05 * truck.lane_dir;
                let f_lon = if (target_vx - linvel[0]) * truck.lane_dir > 0.0 {
                    fx.clamp(-6_800.0, 6_800.0)
                } else {
                    ((target_vx - linvel[0]) * 14_000.0).clamp(-8_000.0, 8_000.0)
                };
                let z_err = (TRUCK_LANE_Z - pose.pos[2]) as f32;
                let f_lat = (z_err * 9_000.0 - linvel[2] * 12_000.0).clamp(-12_000.0, 12_000.0);
                self.coord
                    .macro_world
                    .add_impulse(truck.chassis, [f_lon * dt_f, 0.0, f_lat * dt_f]);

                let q_src = engine_to_source_rotation(pose.rot).unwrap_or([1.0, 0.0, 0.0, 0.0]);
                let yaw = yaw_from_source_quat_wxyz(q_src);
                let tau_yaw = (-yaw * 22_000.0 - angvel[1] * 28_000.0).clamp(-40_000.0, 40_000.0);
                self.coord
                    .macro_world
                    .add_angular_impulse(truck.chassis, [0.0, tau_yaw * dt_f, 0.0]);
            }
        }

        // 3. Collect Goose 458-D sensors & step 50 Hz dual-policy controller.
        let extero_valid = if self.extero_perceptive { 1.0 } else { 0.0 };
        let robot_world = if let Some(micro) = self.coord.micro_world.as_ref() {
            micro
        } else {
            &self.coord.macro_world
        };
        if let Ok((sensors, s15, actor_scan, body_frame)) = self.goose.collect_sensors_in_world(
            robot_world,
            &self.jolt_cfg,
            self.sim_time_s,
            extero_valid,
        ) {
            self.controller.update_system15_sensors(s15);
            let mode_override = if self.stand_hold_latched
                && vx.abs() < 0.02
                && vy.abs() < 0.02
                && vyaw.abs() < 0.02
                && !self.crouch_latched
                && !self.grab_latched
            {
                Some(GooseMode::Stand)
            } else {
                None
            };
            let target_com_h = if self.crouch_latched {
                Some(0.22)
            } else {
                None
            };
            let opts = V3StepOptions {
                sprint,
                crouch: self.crouch_latched,
                stand_hold: self.stand_hold_latched,
                target_torso_pitch_rad: self.grab_latched.then_some(0.45),
            };
            if let Ok((targets, telemetry, _obs)) = self.controller.step_velocity_3c(
                &sensors,
                extero_valid,
                Some(&actor_scan),
                vx,
                vy,
                vyaw,
                target_com_h,
                self.upper_6dof,
                0.0,
                mode_override,
                None,
                opts,
            ) {
                let tau_scale = self.controller.effective_torque_scale();
                let _ = self
                    .goose
                    .set_joint_targets_with_torque_scale(&targets, tau_scale);
                self.last_skill = telemetry.active_skill;
                self.last_gait = format!("{:?}", telemetry.gait_state);
                self.last_speed_mps =
                    s15.vel_body_mps[0].hypot(s15.vel_body_mps[1]);
                self.last_up_z = body_frame.up_z;
                self.last_com_h_m = body_frame.com_height_m;
                self.last_foot_forces = [
                    body_frame.left_sole_force_n,
                    body_frame.right_sole_force_n,
                ];
                self.last_all_safe = telemetry.up_z > 0.5 && body_frame.head_beak_force_n < 120.0;
                self.last_standup_retry_count = telemetry.standup_retry_count;
                self.last_unstick_reflex_active = telemetry.unstick_reflex_active;
                self.last_derate = format!("{tau_scale:.2}x");
                self.last_goal_status = if self.grab_latched {
                    "grab_active".into()
                } else {
                    "idle".into()
                };
                self.last_terrain = summarize_scan(&actor_scan, self.extero_perceptive);
                self.last_scan_hits = build_scan_hit_points_yup(
                    body_frame.root_pos_engine,
                    body_frame.root_rot_source_wxyz,
                    &actor_scan,
                    self.extero_perceptive,
                );
            }
        }

        // 4. Advance nested Macro (50 Hz) + Micro (200 Hz = 4 substeps) physics.
        let t_total0 = Instant::now();
        if let Ok(rep) = self.coord.step_macro_and_micro(DT_MACRO_S as f32) {
            self.last_micro_ms = rep.micro_step_total_ms as f32;
            self.last_macro_ms = (t_total0.elapsed().as_secs_f64() * 1000.0
                - rep.micro_step_total_ms)
                .max(0.0) as f32;
        } else {
            self.last_macro_ms = t_macro0.elapsed().as_secs_f32() * 1000.0;
        }
        self.macro_ms_sum += f64::from(self.last_macro_ms);
        self.micro_ms_sum += f64::from(self.last_micro_ms);
        self.step_count += 1;
        self.sim_time_s += DT_MACRO_S;

        if let Ok(st_after) = self.goose.read_raw_state() {
            self.curr_goose_poses = extract_goose_poses(&st_after);
        }
        self.curr_dozer = bulldozer_visual_pose(&self.dozer, &self.dozer_spec);
        self.curr_truck = self
            .truck
            .as_ref()
            .and_then(|t| read_truck_pose(&self.coord.macro_world, t));

        if self.gpu_grains {
            let mut tools = Vec::with_capacity(3);
            tools.push(build_blade_tool_descriptor(
                &prev_blade,
                &curr_blade,
                prev_blade_rot,
                curr_blade_rot,
                &self.dozer,
                &self.dozer_spec,
            ));
            for slot in 0..2 {
                if let Some(idx) = self.foot_body_indices[slot]
                    && let Some(pose) = self.curr_goose_poses.get(idx)
                {
                    let prev_p = self.prev_foot_pos[slot];
                    self.prev_foot_pos[slot] = pose.translation;
                    tools.push(build_foot_tool_descriptor(
                        prev_p,
                        pose,
                        self.robot_mass_kg,
                    ));
                }
            }
            self.pending_gpu_tools = Some(tools);
        }
    }

    fn queue_gpu_spawn_orders(&mut self, orders: &[GrainSpawnOrder]) {
        let cap = self.gpu_grain_capacity.max(1);
        let mut cursor = self.gpu_next_slot % cap;
        let mut batch_start = cursor;
        let mut batch: Vec<GpuGrainState> = Vec::with_capacity(orders.len());

        for o in orders {
            if cursor == 0 && !batch.is_empty() {
                self.pending_gpu_spawns.push((batch_start, std::mem::take(&mut batch)));
                batch_start = 0;
            }
            batch.push(spawn_order_to_gpu_grain(o));
            cursor += 1;
            if cursor >= cap {
                self.pending_gpu_spawns.push((batch_start, std::mem::take(&mut batch)));
                cursor = 0;
                batch_start = 0;
            }
        }
        if !batch.is_empty() {
            self.pending_gpu_spawns.push((batch_start, batch));
        }
        self.gpu_next_slot = cursor;
    }
}

pub fn run_goose_app(cfg: GooseAppConfig) -> Result<(), String> {
    let flags = check_jolt_abi().map_err(|e| format!("sai_jolt.dll check failed: {e}"))?;
    let bundle_root = default_handoff_bundle_root()
        .ok_or("missing frozen Goose bundle (artifacts/goose_v03r3_280_handoff_20261130/bundle)")?;
    let v3_root = find_default_v3_artifacts_root()
        .ok_or("missing Goose V3 artifacts root (artifacts/goose_v03r3_ppo_v3)")?;
    let mut registry = GooseV3PolicyRegistry::discover(&v3_root)
        .map_err(|e| format!("failed to discover Goose V3 policies at {}: {e}", v3_root.display()))?;
    if let Some(ref p) = cfg.standup_onnx {
        apply_skill_override(&mut registry, "standup", p)?;
        println!("Override standup ONNX: {}", p.display());
    }
    if let Some(ref p) = cfg.locomotion_onnx {
        apply_skill_override(&mut registry, "locomotion", p)?;
        println!("Override locomotion ONNX: {}", p.display());
    }
    let ort_path = find_default_ort_dylib();
    let visual_xml = if bundle_root.join("light/robot.xml").is_file() {
        bundle_root.join("light/robot.xml")
    } else {
        bundle_root.join("sailab/light/robot.xml")
    };
    let visual_model = GooseVisualModel::load_from_robot_xml(&visual_xml)
        .map_err(|e| format!("failed to load Goose visual meshes: {e}"))?;

    let asset_root = validate_render_asset_root(&default_asset_root())?;
    let sim_state = SimWorldState::build(
        cfg.scene,
        cfg.variant,
        cfg.topology,
        cfg.gpu_grains,
        cfg.demo_earthworks,
        cfg.demo_recovery,
        cfg.demo_course,
        None,
        bundle_root,
        registry,
        ort_path,
    )?;

    let mut app = App::new();
    app.insert_resource(bevy::winit::WinitSettings::continuous())
        .insert_resource(visual_model)
        .insert_resource(GoosePalette::Cream)
        .insert_resource(GooseDebugOverlay {
            show_height_scan: cfg.demo_earthworks || cfg.demo_recovery || cfg.demo_course.is_some(),
            show_foot_forces: cfg.demo_earthworks || cfg.demo_recovery || cfg.demo_course.is_some(),
            // UnifiedHudPlugin owns KeyCode::F2; goose_app mirrors it each frame.
            toggle_key: None,
        })
        .insert_resource(UnifiedHudConfig { handle_f1_f2: true })
        .insert_non_send(sim_state)
        .insert_resource(match (cfg.scene, cfg.demo_earthworks, cfg.demo_recovery, cfg.demo_course) {
            (GooseSceneKind::JoltPlayground, _, _, Some(DemoCourseMode::Stairs)) => CameraRig {
                mode: CameraMode::ChaseFollow,
                yaw: -2.80,
                pitch: 0.26,
                distance: 2.20,
                orbit_target: Vec3::new(1.1, 0.35, 0.0),
            },
            (GooseSceneKind::JoltPlayground, _, _, Some(_)) => CameraRig {
                mode: CameraMode::ChaseFollow,
                yaw: -0.30,
                pitch: 0.24,
                distance: 2.85,
                orbit_target: Vec3::new(0.0, 0.35, 0.0),
            },
            (GooseSceneKind::JoltPlayground, _, true, None) => CameraRig {
                mode: CameraMode::ChaseFollow,
                yaw: -0.45,
                pitch: 0.34,
                distance: 3.10,
                orbit_target: Vec3::new(0.0, 0.35, 0.0),
            },
            (GooseSceneKind::JoltPlayground, true, false, None) => CameraRig {
                mode: CameraMode::ChaseFollow,
                yaw: 1.10,
                pitch: 0.42,
                distance: 12.6,
                orbit_target: Vec3::new(0.5, 0.45, 4.2),
            },
            (GooseSceneKind::JoltPlayground, false, false, None) => CameraRig {
                mode: CameraMode::ChaseFollow,
                yaw: 0.62,
                pitch: 0.28,
                distance: 4.35,
                orbit_target: Vec3::new(0.0, 0.35, 0.0),
            },
            (GooseSceneKind::WindpassEarthworks, _, _, _) => CameraRig::default(),
        })
        .insert_resource(AppRuntimeOptions {
            auto_exit_s: cfg.auto_exit_s,
            screenshot: cfg.screenshot,
            screenshot_triggered: false,
            screenshot_done: Arc::new(AtomicBool::new(false)),
            screenshot_sent_at_s: None,
            record_dir: cfg.record_dir,
            record_fps: cfg.record_fps.max(1.0),
            record_dir_created: false,
            record_in_flight: Arc::new(AtomicBool::new(false)),
            record_sent_at_s: None,
            record_frame_idx: 0,
            next_record_sim_s: 0.0,
            elapsed_wall_s: 0.0,
            rendered_frames: 0,
            frame_dts_ms: Vec::with_capacity(512),
            perf_printed: false,
        })
        .insert_resource(JoltAbiFlags(flags))
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: asset_root.to_string_lossy().into_owned(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: format!(
                            "Sai_Labs Unified — {} (Bevy 0.20.1 + Jolt 5.6.0)",
                            cfg.scene.as_str()
                        ),
                        resolution: (1920, 1080).into(),
                        present_mode: PresentMode::AutoVsync,
                        ..default()
                    }),
                    ..default()
                }),
        );

    if cfg.scene == GooseSceneKind::WindpassEarthworks {
        let station_scene = StationScene::load(&asset_root)?;
        app.insert_resource(StationExternalCamera)
            .insert_resource(station_scene)
            .add_plugins(StationVisualPlugin);
    }

    app.add_plugins((
        GooseVisualPlugin,
        SoilAndVehiclesVisualPlugin,
        UnifiedHudPlugin,
    ));
    if cfg.gpu_grains {
        app.add_plugins(SoilGpuPlugin {
            config: SoilGpuConfig::default(),
            feedback_cfg: GrainFeedbackConfig::default(),
        });
    }
    app.add_systems(Startup, setup_unified_scene_lighting_and_camera)
    .add_systems(
        Update,
        (
            handle_global_and_mode_inputs,
            step_simulation_and_push_visuals.after(handle_global_and_mode_inputs),
            update_unified_camera.after(step_simulation_and_push_visuals),
            handle_auto_exit_and_screenshot,
        ),
    );

    let exit = app.run();
    match exit {
        AppExit::Success => Ok(()),
        AppExit::Error(code) => Err(format!("Unified Goose window exited with error {code}")),
    }
}

fn setup_unified_scene_lighting_and_camera(
    mut commands: Commands,
    sim: NonSend<SimWorldState>,
    jolt_flags: Res<JoltAbiFlags>,
    mut hud: ResMut<UnifiedHudState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
) {
    if sim.demo_earthworks || sim.demo_recovery {
        hud.height_scan_gizmos = true;
    }
    info!(
        scene = sim.scene.as_str(),
        variant = ?sim.variant,
        topology = ?sim.topology,
        gpu_grains = sim.gpu_grains,
        demo_earthworks = sim.demo_earthworks,
        jolt_flags = format_args!("0x{:x}", jolt_flags.0),
        "UNIFIED_GOOSE_WORLD_INIT"
    );
    if sim.scene == GooseSceneKind::JoltPlayground {
        if let Some(ref t) = sim.curr_truck {
            info!(
                pos = ?t.chassis.translation,
                "TRUCK_INITIAL_POSE"
            );
        }
        commands.insert_resource(ClearColor(Color::srgb(0.58, 0.75, 0.92)));
        commands.insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.68, 0.79, 0.96),
            brightness: 135.0,
            affects_lightmapped_meshes: true,
        });
        commands.insert_resource(bevy::light::DirectionalLightShadowMap { size: 4096 });
        commands.spawn((
            bevy::light::CascadeShadowConfigBuilder {
                num_cascades: 4,
                minimum_distance: 0.05,
                maximum_distance: 62.0,
                first_cascade_far_bound: 11.0,
                overlap_proportion: 0.25,
            }
            .build(),
            DirectionalLight {
                color: Color::srgb(1.0, 0.95, 0.87),
                illuminance: 19_500.0,
                shadow_maps_enabled: true,
                shadow_depth_bias: 0.05,
                shadow_normal_bias: 1.6,
                ..default()
            },
            Transform::from_rotation(Quat::from_euler(
                EulerRot::YXZ,
                52_f32.to_radians(),
                -32_f32.to_radians(),
                0.0,
            )),
        ));
        // Visual counterparts for the 5-in-1 Live Obstacle Proving Course.
        let course = build_jolt_playground_course();
        for b in &course.boxes {
            let mat = std_materials.add(StandardMaterial {
                base_color: Color::srgb(b.color_srgb[0], b.color_srgb[1], b.color_srgb[2]),
                perceptual_roughness: b.roughness,
                ..default()
            });
            commands.spawn((
                Name::new(b.name),
                Mesh3d(meshes.add(Cuboid::new(
                    b.half_extents[0] * 2.0,
                    b.half_extents[1] * 2.0,
                    b.half_extents[2] * 2.0,
                ))),
                MeshMaterial3d(mat),
                Transform::from_xyz(b.center[0], b.center[1], b.center[2]),
            ));
        }
        for w in &course.wedges {
            let mat = std_materials.add(StandardMaterial {
                base_color: Color::srgb(w.color_srgb[0], w.color_srgb[1], w.color_srgb[2]),
                perceptual_roughness: w.roughness,
                ..default()
            });
            commands.spawn((
                Name::new(w.name),
                Mesh3d(meshes.add(build_wedge_mesh(*w))),
                MeshMaterial3d(mat),
                Transform::IDENTITY,
            ));
        }
        // Decorative non-colliding lane markers for Open Sprint (z in [-8.5, -5.5]) and Earthworks (z in [+5.0, +10.5]).
        let sprint_mat = std_materials.add(StandardMaterial {
            base_color: Color::srgb(0.95, 0.90, 0.72),
            perceptual_roughness: 0.90,
            ..default()
        });
        let earth_mat = std_materials.add(StandardMaterial {
            base_color: Color::srgb(0.76, 0.48, 0.16),
            perceptual_roughness: 0.92,
            ..default()
        });
        for (name, x, z, sx, sz, mat) in [
            ("course/sprint_lane_edge_n", 1.0, -8.5, 18.0, 0.08, sprint_mat.clone()),
            ("course/sprint_lane_edge_s", 1.0, -5.5, 18.0, 0.08, sprint_mat),
            ("course/earthworks_edge_n", 1.75, 5.0, 18.5, 0.10, earth_mat.clone()),
            ("course/earthworks_edge_s", 1.75, 10.5, 18.5, 0.10, earth_mat),
        ] {
            commands.spawn((
                Name::new(name),
                Mesh3d(meshes.add(Cuboid::new(sx, 0.008, sz))),
                MeshMaterial3d(mat),
                Transform::from_xyz(x, 0.004, z),
            ));
        }
    }

    commands.spawn((
        Camera3d::default(),
        UnifiedMainCamera,
        Msaa::Sample4,
        Projection::Perspective(PerspectiveProjection {
            fov: 48_f32.to_radians(),
            near: 0.02,
            far: 400.0,
            ..default()
        }),
        Transform::from_xyz(2.0, 1.3, 2.2).looking_at(Vec3::new(0.0, 0.35, 0.0), Vec3::Y),
    ));
}

fn toggle_goose_dozer_mode(current: ControlMode) -> ControlMode {
    match current {
        ControlMode::Goose3C => ControlMode::Bulldozer,
        ControlMode::Bulldozer | ControlMode::FreeEdit => ControlMode::Goose3C,
    }
}

fn toggle_free_edit_mode(current: ControlMode) -> ControlMode {
    match current {
        ControlMode::FreeEdit => ControlMode::Goose3C,
        ControlMode::Goose3C | ControlMode::Bulldozer => ControlMode::FreeEdit,
    }
}

fn apply_mode_switch_keys(
    keys: &ButtonInput<KeyCode>,
    control_mode: &mut ControlMode,
    stand_hold_latched: &mut bool,
) {
    if keys.just_pressed(KeyCode::Tab) {
        *control_mode = toggle_goose_dozer_mode(*control_mode);
        if *control_mode == ControlMode::Goose3C {
            *stand_hold_latched = false;
        }
    }
    if keys.just_pressed(KeyCode::F3) {
        *control_mode = toggle_free_edit_mode(*control_mode);
        if *control_mode == ControlMode::Goose3C {
            *stand_hold_latched = false;
        }
    }
}

fn compute_bulldozer_controls(keys: &ButtonInput<KeyCode>, float_mode: bool) -> BulldozerControls {
    let mut ctrl = BulldozerControls {
        float_mode,
        ..Default::default()
    };
    if keys.pressed(KeyCode::KeyW) {
        ctrl.drive += 1.0;
    }
    if keys.pressed(KeyCode::KeyS) {
        ctrl.drive -= 1.0;
    }
    if keys.pressed(KeyCode::KeyA) {
        ctrl.steer -= 1.0;
    }
    if keys.pressed(KeyCode::KeyD) {
        ctrl.steer += 1.0;
    }
    // dirtTown R9 hydraulic binding: pushing forward (ArrowUp) lowers blade, ArrowDown raises blade.
    if keys.pressed(KeyCode::ArrowUp) {
        ctrl.lift -= 1.0;
    }
    if keys.pressed(KeyCode::ArrowDown) {
        ctrl.lift += 1.0;
    }
    if keys.pressed(KeyCode::ArrowLeft) {
        ctrl.angle -= 1.0;
    }
    if keys.pressed(KeyCode::ArrowRight) {
        ctrl.angle += 1.0;
    }
    if keys.pressed(KeyCode::KeyQ) {
        ctrl.tilt -= 1.0;
    }
    if keys.pressed(KeyCode::KeyE) {
        ctrl.tilt += 1.0;
    }
    if keys.pressed(KeyCode::KeyI) {
        ctrl.pitch -= 1.0;
    }
    if keys.pressed(KeyCode::KeyK) {
        ctrl.pitch += 1.0;
    }
    if keys.pressed(KeyCode::Space) {
        ctrl.brake = 1.0;
    }
    ctrl
}

fn compute_goose_3c_inputs(
    keys: &ButtonInput<KeyCode>,
    stand_hold_latched: &mut bool,
) -> (f32, f32, f32, bool) {
    let (mut vx, mut vy, mut vyaw, mut sprint) = (0.0_f32, 0.0_f32, 0.0_f32, false);
    if keys.pressed(KeyCode::KeyW) {
        vx += 0.45;
        if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight) {
            vx = 0.85;
            sprint = true;
        }
    }
    if keys.pressed(KeyCode::KeyS) {
        vx -= 0.30;
    }
    if keys.pressed(KeyCode::KeyQ) {
        vy += 0.25;
    }
    if keys.pressed(KeyCode::KeyE) {
        vy -= 0.25;
    }
    if keys.pressed(KeyCode::KeyA) {
        vyaw += 0.55;
    }
    if keys.pressed(KeyCode::KeyD) {
        vyaw -= 0.55;
    }
    if vx.abs() > 0.02 || vy.abs() > 0.02 || vyaw.abs() > 0.02 {
        *stand_hold_latched = false;
    }
    (vx, vy, vyaw, sprint)
}

#[allow(clippy::too_many_arguments)]
fn handle_global_and_mode_inputs(
    keys: Res<ButtonInput<KeyCode>>,
    mut sim: NonSendMut<SimWorldState>,
    mut palette: ResMut<GoosePalette>,
    mut cam: ResMut<CameraRig>,
    mut hud: ResMut<UnifiedHudState>,
    mut overlay: ResMut<GooseDebugOverlay>,
) {
    // Pause strictly on P (NEVER Space!).
    if keys.just_pressed(KeyCode::KeyP) {
        sim.paused = !sim.paused;
    }
    hud.paused = sim.paused;

    // Mirror UnifiedHudPlugin F2 toggle into GooseDebugOverlay (zero conflict).
    overlay.show_height_scan = hud.height_scan_gizmos;
    overlay.show_foot_forces = hud.height_scan_gizmos;

    // Clean 2-way Tab toggle (Goose3C <-> Bulldozer); F3 toggles FreeEdit.
    let mut mode = sim.control_mode;
    let mut stand_hold = sim.stand_hold_latched;
    apply_mode_switch_keys(&keys, &mut mode, &mut stand_hold);
    sim.control_mode = mode;
    sim.stand_hold_latched = stand_hold;
    if keys.just_pressed(KeyCode::KeyF) && sim.control_mode == ControlMode::Bulldozer {
        sim.dozer.floating = !sim.dozer.floating;
    }
    if keys.just_pressed(KeyCode::KeyV) {
        cam.mode = cam.mode.next();
    }
    if keys.just_pressed(KeyCode::KeyT) {
        *palette = palette.next();
    }
    if keys.just_pressed(KeyCode::KeyM) {
        sim.extero_perceptive = !sim.extero_perceptive;
    }
    if keys.just_pressed(KeyCode::KeyC) && sim.control_mode == ControlMode::Goose3C {
        sim.crouch_latched = !sim.crouch_latched;
        if sim.crouch_latched {
            sim.stand_hold_latched = false;
        }
    }
    if keys.just_pressed(KeyCode::Digit7) && sim.control_mode == ControlMode::Goose3C {
        sim.stand_hold_latched = !sim.stand_hold_latched;
    }
    if keys.just_pressed(KeyCode::KeyG) && sim.control_mode == ControlMode::Goose3C {
        sim.grab_latched = !sim.grab_latched;
    }
    if keys.just_pressed(KeyCode::KeyF) && sim.control_mode == ControlMode::Goose3C {
        sim.controller.trigger_standup();
        sim.stand_hold_latched = false;
        sim.crouch_latched = false;
    }
    if keys.just_pressed(KeyCode::KeyB) && sim.control_mode == ControlMode::Goose3C {
        sim.grab_latched = false;
    }
    if keys.just_pressed(KeyCode::KeyH) && sim.control_mode == ControlMode::Goose3C {
        sim.upper_6dof = [0.0; 6];
    }
    if keys.just_pressed(KeyCode::KeyX) && sim.control_mode == ControlMode::Goose3C {
        let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
        if let Ok(st) = sim.goose.read_raw_state() {
            let root_idx = sim.goose.root_body_idx();
            let torso_id = st.body_ids[root_idx];
            if torso_id != SAI_JOLT_INVALID_BODY {
                let q_src =
                    engine_to_source_rotation(st.root_rot).unwrap_or([1.0, 0.0, 0.0, 0.0]);
                let yaw = yaw_from_source_quat_wxyz(q_src);
                let yaw_rot = Quat::from_rotation_y(yaw);
                let robot_world = sim.coord.robot_world_mut();
                if shift {
                    // 160 N*s lateral+aft knockdown impulse + 32 N*m*s roll/pitch angular impulse.
                    let lin = yaw_rot * Vec3::new(-0.55, 0.0, 0.835).normalize() * 160.0;
                    let ang = yaw_rot * Vec3::new(0.85, 0.0, 0.525).normalize() * 32.0;
                    robot_world.add_impulse(torso_id, lin.to_array());
                    robot_world.add_angular_impulse(torso_id, ang.to_array());
                    sim.crouch_latched = false;
                } else {
                    // 65 N*s lateral/aft stumble impulse.
                    let lin = yaw_rot * Vec3::new(-0.35, 0.0, 0.94).normalize() * 65.0;
                    robot_world.add_impulse(torso_id, lin.to_array());
                }
            }
        }
        sim.stand_hold_latched = false;
    }

    // Live reset (R) or variant toggle (O).
    let toggle_variant = keys.just_pressed(KeyCode::KeyO) && sim.control_mode == ControlMode::Goose3C;
    let reset_all = keys.just_pressed(KeyCode::KeyR);
    let teleport_preset = if sim.scene == GooseSceneKind::WindpassEarthworks {
        if keys.just_pressed(KeyCode::Digit1) {
            Some(0)
        } else if keys.just_pressed(KeyCode::Digit2) {
            Some(1)
        } else if keys.just_pressed(KeyCode::Digit3) {
            Some(2)
        } else if keys.just_pressed(KeyCode::Digit4) {
            Some(3)
        } else {
            None
        }
    } else {
        None
    };

    if toggle_variant || reset_all || teleport_preset.is_some() {
        let next_variant = if toggle_variant {
            match sim.variant {
                GooseVariant::Light => GooseVariant::Heavy,
                GooseVariant::Heavy => GooseVariant::Light,
            }
        } else {
            sim.variant
        };
        let spawn_override = teleport_preset.map(|idx| {
            let p = WINDPASS_SPAWN_PRESETS[idx].position;
            [f64::from(p[0]), f64::from(p[1]) + 0.015, f64::from(p[2])]
        });
        if let Ok(mut rebuilt) = SimWorldState::build(
            sim.scene,
            next_variant,
            sim.topology,
            sim.gpu_grains,
            sim.demo_earthworks,
            sim.demo_recovery,
            sim.demo_course,
            spawn_override,
            sim.bundle_root.clone(),
            sim.registry.clone(),
            sim.ort_path.clone(),
        ) {
            rebuilt.control_mode = sim.control_mode;
            rebuilt.extero_perceptive = sim.extero_perceptive;
            rebuilt.gpu_clear_spawns = sim.gpu_grains;
            *sim = rebuilt;
        }
    }

    // FreeEdit live terrain sculpting right in front of Goose.
    if sim.control_mode == ControlMode::FreeEdit {
        let (gx, gz) = sim
            .curr_goose_poses
            .first()
            .map_or((0.0, -2.0), |p| (p.translation[0] + 1.8, p.translation[2]));
        if keys.just_pressed(KeyCode::BracketLeft) {
            if let Some(r) = sim.surface.sculpt_crater(gx, gz, 1.4, 0.25) {
                sim.sync_dirty_rect_to_jolt(r);
            }
        }
        if keys.just_pressed(KeyCode::BracketRight) {
            if let Some(r) = sim
                .surface
                .sculpt_ramp(gx, gz, gx + 3.0, gz, 2.0, 0.45, SoilMaterial::Gravel)
            {
                sim.sync_dirty_rect_to_jolt(r);
            }
        }
        if keys.just_pressed(KeyCode::Backslash) {
            if let Some(r) = sim
                .surface
                .sculpt_trench(gx, gz - 1.5, gx, gz + 1.5, 1.1, 0.22)
            {
                sim.sync_dirty_rect_to_jolt(r);
            }
        }
        if keys.just_pressed(KeyCode::Backspace) {
            let r = sim.surface.reset_yard(SoilMaterial::Dirt);
            sim.sync_dirty_rect_to_jolt(r);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_simulation_and_push_visuals(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    gamepads: Query<&Gamepad>,
    palette: Res<GoosePalette>,
    mut sim: NonSendMut<SimWorldState>,
    mut terrain_vis: ResMut<TerrainVisualGrid>,
    mut goose_vis: ResMut<GooseVisualFrame>,
    mut vehicle_vis: ResMut<VehicleVisualFrame>,
    mut cargo_vis: ResMut<CargoVisualFrame>,
    mut grain_vis: ResMut<GrainVisualState>,
    mut gpu_input: Option<ResMut<SoilGpuFrameInput>>,
    gpu_feedback: Option<Res<SoilGpuFeedbackState>>,
    mut hud: ResMut<UnifiedHudState>,
) {
    // 0. Drain compact < 4 KB M3 GPU XPBD feedback (100% raw blade force, clamped light-robot telemetry, deposits -> TerrainSurface).
    if sim.gpu_grains && let Some(fb) = gpu_feedback.as_ref() && fb.is_changed() {
        sim.last_gpu_awake_grains = fb.latest.awake_grains;
        for imp in &fb.latest.tool_impulses {
            if imp.tool_index == 0 {
                sim.dozer.blade_force_n = imp.avg_force_n;
                sim.last_gpu_blade_force_n = imp.avg_force_n;
            } else if imp.clamped {
                sim.last_gpu_foot_clamped = true;
            }
        }
        if !fb.latest.deposits.is_empty() {
            const DEPOSIT_RADIUS_M: f32 = 0.20;
            // Exact cosine-bell integral over disk: V = h * r^2 * pi * (0.5 - 2/pi^2).
            const COSINE_DISK_FACTOR: f32 = 0.934_790_6;
            let mut dep_union: Option<DirtyRect> = None;
            for dep in &fb.latest.deposits {
                if !dep.volume_m3.is_finite() || dep.volume_m3 <= 0.0 {
                    continue;
                }
                let mat = soil_material_from_id(dep.material_id);
                let h = (dep.volume_m3 / (COSINE_DISK_FACTOR * DEPOSIT_RADIUS_M * DEPOSIT_RADIUS_M))
                    .clamp(0.0, 0.25);
                if let Some(rect) = sim
                    .surface
                    .deposit_pile(dep.pos_m[0], dep.pos_m[2], DEPOSIT_RADIUS_M, h, mat)
                {
                    dep_union = Some(dep_union.map_or(rect, |u| u.union(rect)));
                    sim.last_gpu_deposits += 1;
                }
            }
            if let Some(rect) = dep_union {
                sim.sync_dirty_rect_to_jolt(rect);
            }
        }
    }

    let dt = time.delta_secs_f64().clamp(0.0, 0.1);
    if dt > 1e-5 {
        let inst_fps = (1.0 / dt) as f32;
        sim.fps_ema = sim.fps_ema * 0.90 + inst_fps * 0.10;
    }

    // Gather keyboard + gamepad inputs for active mode.
    let (mut vx, mut vy, mut vyaw, mut sprint) = (0.0_f32, 0.0_f32, 0.0_f32, false);
    let mut dozer_ctrl = BulldozerControls::default();

    if sim.control_mode == ControlMode::Goose3C {
        let mut stand_hold = sim.stand_hold_latched;
        let (kvx, kvy, kvyaw, ksprint) = compute_goose_3c_inputs(&keys, &mut stand_hold);
        sim.stand_hold_latched = stand_hold;
        vx = kvx;
        vy = kvy;
        vyaw = kvyaw;
        sprint = ksprint;
        // Upper 6-DoF neck/head/beak nudges.
        let step_u = 0.025_f32;
        if keys.pressed(KeyCode::ArrowLeft) {
            sim.upper_6dof[0] = (sim.upper_6dof[0] + step_u).clamp(-0.45, 0.45);
        }
        if keys.pressed(KeyCode::ArrowRight) {
            sim.upper_6dof[0] = (sim.upper_6dof[0] - step_u).clamp(-0.45, 0.45);
        }
        if keys.pressed(KeyCode::ArrowUp) {
            sim.upper_6dof[1] = (sim.upper_6dof[1] - step_u).clamp(-0.4, 0.8);
        }
        if keys.pressed(KeyCode::ArrowDown) {
            sim.upper_6dof[1] = (sim.upper_6dof[1] + step_u).clamp(-0.4, 0.8);
        }
        if keys.pressed(KeyCode::KeyI) {
            sim.upper_6dof[3] = (sim.upper_6dof[3] - step_u).clamp(-0.8, 0.4);
        }
        if keys.pressed(KeyCode::KeyK) {
            sim.upper_6dof[3] = (sim.upper_6dof[3] + step_u).clamp(-0.8, 0.4);
        }
        for gp in &gamepads {
            let lx = gp.get(GamepadAxis::LeftStickX).unwrap_or(0.0);
            let ly = gp.get(GamepadAxis::LeftStickY).unwrap_or(0.0);
            let rx = gp.get(GamepadAxis::RightStickX).unwrap_or(0.0);
            if ly.abs() > 0.12 {
                vx += ly * 0.45;
            }
            if lx.abs() > 0.12 {
                vy -= lx * 0.25;
            }
            if rx.abs() > 0.12 {
                vyaw -= rx * 0.55;
            }
            if gp.pressed(GamepadButton::LeftTrigger) {
                sprint = true;
                vx = vx.max(0.80);
            }
        }
        if vx.abs() > 0.02 || vy.abs() > 0.02 || vyaw.abs() > 0.02 {
            sim.stand_hold_latched = false;
        }
    } else if sim.control_mode == ControlMode::Bulldozer {
        dozer_ctrl = compute_bulldozer_controls(&keys, sim.dozer.floating);
        if dozer_ctrl.lift.abs() > 0.01 {
            sim.dozer.floating = false;
            dozer_ctrl.float_mode = false;
        }
    }

    if sim.demo_earthworks {
        let t = sim.sim_time_s;
        let arm_h = sim.dozer.arm_height_m(&sim.dozer_spec);
        // Scripted earthworks showcase: lower blade deep into dirt (-0.26 m) & plow a shaded trench + GPU clods.
        if t < 1.1 {
            dozer_ctrl.lift = -1.0;
            dozer_ctrl.drive = 0.46;
        } else if t < 6.8 {
            dozer_ctrl.lift = if arm_h > -0.26 { -0.80 } else { 0.0 };
            dozer_ctrl.drive = 0.62;
        }
        // Simultaneously walk Goose forward using live locomotion_v3.onnx + F2 height scan gizmos.
        if t >= 1.5 && t <= 6.2 {
            vx = 0.45;
            sim.stand_hold_latched = false;
        }
    }

    if sim.demo_recovery {
        let t = sim.step_count as f32 * DT_MACRO_S as f32;
        if sim.step_count % 25 == 0 {
            let p = sim
                .curr_goose_poses
                .first()
                .map_or([0.0; 3], |pose| pose.translation);
            println!(
                "DEMO_RECOVERY_STATE t={t:.2} x={:.2} y={:.2} z={:.2} up_z={:.3} retry={}",
                p[0], p[1], p[2], sim.last_up_z, sim.last_standup_retry_count
            );
        }
        if t < 1.8 {
            vx = 0.42;
            sim.stand_hold_latched = false;
        } else if !sim.demo_knockdown_fired {
            if let Ok(st) = sim.goose.read_raw_state() {
                let root_idx = sim.goose.root_body_idx();
                let torso_id = st.body_ids[root_idx];
                if torso_id != SAI_JOLT_INVALID_BODY {
                    let q_src =
                        engine_to_source_rotation(st.root_rot).unwrap_or([1.0, 0.0, 0.0, 0.0]);
                    let yaw = yaw_from_source_quat_wxyz(q_src);
                    let yaw_rot = Quat::from_rotation_y(yaw);
                    let robot_world = sim.coord.robot_world_mut();
                    // In-place lateral/roll topple away from bulldozer (z=+7.6) so Goose lands cleanly in front of stairs.
                    let lin = yaw_rot * Vec3::new(-0.20, 0.0, -0.98).normalize() * 38.0;
                    let ang = yaw_rot * Vec3::new(0.82, 0.0, -0.57).normalize() * 30.0;
                    robot_world.add_impulse(torso_id, lin.to_array());
                    robot_world.add_angular_impulse(torso_id, ang.to_array());
                    sim.crouch_latched = false;
                    sim.stand_hold_latched = false;
                    sim.demo_knockdown_fired = true;
                    println!(
                        "DEMO_RECOVERY_EVENT t={t:.2} action=knockdown_fired torso_id={torso_id}"
                    );
                }
            }
            vx = 0.0;
        } else if t < 9.0 {
            vx = 0.0;
        } else {
            vx = 0.42;
            sim.stand_hold_latched = false;
        }
    }

    if let Some(mode) = sim.demo_course {
        let t = sim.step_count as f32 * DT_MACRO_S as f32;
        if sim.step_count % 25 == 0 {
            let p = sim
                .curr_goose_poses
                .first()
                .map_or([0.0; 3], |pose| pose.translation);
            println!(
                "DEMO_COURSE_STATE mode={mode:?} t={t:.2} x={:.2} y={:.2} z={:.2} up_z={:.3} skill={} gait={}",
                p[0], p[1], p[2], sim.last_up_z, sim.last_skill, sim.last_gait
            );
        }
        match mode {
            DemoCourseMode::Ramp => {
                if (0.6..21.0).contains(&t) {
                    vx = 0.45;
                    sim.stand_hold_latched = false;
                } else {
                    vx = 0.0;
                }
            }
            DemoCourseMode::Stairs => {
                if (0.6..16.5).contains(&t) {
                    vx = 0.42;
                    sim.stand_hold_latched = false;
                } else {
                    vx = 0.0;
                }
            }
            DemoCourseMode::Gaps => {
                if (0.6..13.0).contains(&t) {
                    vx = 0.45;
                    sim.stand_hold_latched = false;
                } else {
                    vx = 0.0;
                }
            }
            DemoCourseMode::SprintBrake => {
                if (0.6..4.6).contains(&t) {
                    vx = 0.45;
                    sim.stand_hold_latched = false;
                } else if (4.6..8.6).contains(&t) {
                    vx = 0.85;
                    sprint = true;
                    sim.stand_hold_latched = false;
                } else {
                    vx = 0.0;
                    sprint = false;
                }
            }
        }
    }

    if !sim.paused {
        sim.accumulator_s += dt;
        let mut steps = 0u32;
        while sim.accumulator_s >= DT_MACRO_S && steps < MAX_STEPS_PER_FRAME {
            sim.step_once(vx, vy, vyaw, sprint, dozer_ctrl);
            sim.accumulator_s -= DT_MACRO_S;
            steps += 1;
        }
        if steps == MAX_STEPS_PER_FRAME {
            sim.accumulator_s = 0.0;
        }
    }

    // Forward heightfield, spawn batches, and macro step trigger to M3 SoilGpuPlugin.
    if sim.gpu_grains && let Some(gpu_in) = gpu_input.as_mut() {
        if sim.gpu_clear_spawns {
            gpu_in.pending_spawns.clear();
            sim.gpu_clear_spawns = false;
        }
        if sim.gpu_hf_dirty {
            gpu_in.queue_heightfield(sim.surface.heights().to_vec());
            sim.gpu_hf_dirty = false;
        }
        for (start_slot, batch) in std::mem::take(&mut sim.pending_gpu_spawns) {
            gpu_in.queue_spawns(start_slot, batch);
        }
        if let Some(tools) = sim.pending_gpu_tools.take() {
            gpu_in.request_step(tools);
        }
    }

    if sim.gpu_grains {
        grain_vis.capacity = sim.gpu_grain_capacity;
        grain_vis.active_count = sim.last_gpu_awake_grains;
        grain_vis.using_gpu_buffer = true;
    } else {
        grain_vis.using_gpu_buffer = false;
        grain_vis.active_count = 0;
        grain_vis.cpu_instances.clear();
    }

    // Upload initial full terrain chunks once, then incremental dirty chunks only.
    if !sim.terrain_initial_queued {
        sim.terrain_initial_queued = true;
        for cz in 0..TERRAIN_CHUNKS_PER_SIDE {
            // In windpass_earthworks, render deformable chunks only in the exterior
            // earthworks zone (z < -8 m, cz <= 3) so station plaza slabs never z-fight.
            if sim.scene == GooseSceneKind::WindpassEarthworks && cz > 3 {
                continue;
            }
            for cx in 0..TERRAIN_CHUNKS_PER_SIDE {
                if let Ok(chunk) = sim.surface.build_chunk_mesh(cx, cz) {
                    terrain_vis.push_chunk_update(TerrainChunkUpdate {
                        chunk_x: chunk.chunk_x,
                        chunk_z: chunk.chunk_z,
                        positions: chunk.positions,
                        normals: chunk.normals,
                        vertex_colors: chunk.colors,
                        indices: chunk.indices,
                    });
                }
            }
        }
        let _ = sim.surface.dirty_chunks_mut().drain_dirty();
    } else if sim.surface.dirty_chunks().count() > 0 {
        let dirty = sim.surface.dirty_chunks_mut().drain_dirty();
        for (cx, cz) in dirty.into_iter().take(TERRAIN_CHUNK_COUNT) {
            if sim.scene == GooseSceneKind::WindpassEarthworks && cz > 3 {
                continue;
            }
            if let Ok(chunk) = sim.surface.build_chunk_mesh(cx, cz) {
                terrain_vis.push_chunk_update(TerrainChunkUpdate {
                    chunk_x: chunk.chunk_x,
                    chunk_z: chunk.chunk_z,
                    positions: chunk.positions,
                    normals: chunk.normals,
                    vertex_colors: chunk.colors,
                    indices: chunk.indices,
                });
            }
        }
    }

    // Two-frame snapshot pose interpolation (`alpha in [0, 1]`).
    let alpha = (sim.accumulator_s / DT_MACRO_S).clamp(0.0, 1.0) as f32;
    let interp_goose: Vec<([f32; 3], [f32; 4])> = sim
        .prev_goose_poses
        .iter()
        .zip(sim.curr_goose_poses.iter())
        .map(|(a, b)| {
            let p = interpolate_pose(*a, *b, alpha);
            (p.translation, p.rotation_xyzw)
        })
        .collect();
    goose_vis.poses_ordered = Some(interp_goose);
    goose_vis.height_scan_hits_yup = sim.last_scan_hits.clone();
    goose_vis.foot_forces_n = sim.last_foot_forces;

    vehicle_vis.bulldozer = Some(BulldozerVisualPose {
        chassis: interpolate_pose(sim.prev_dozer.chassis, sim.curr_dozer.chassis, alpha),
        lift_arm: interpolate_pose(sim.prev_dozer.lift_arm, sim.curr_dozer.lift_arm, alpha),
        blade: interpolate_pose(sim.prev_dozer.blade, sim.curr_dozer.blade, alpha),
        left_track_travel_m: sim.curr_dozer.left_track_travel_m,
        right_track_travel_m: sim.curr_dozer.right_track_travel_m,
    });
    vehicle_vis.truck = match (sim.prev_truck, sim.curr_truck) {
        (Some(a), Some(b)) => Some(TruckVisualPose {
            chassis: interpolate_pose(a.chassis, b.chassis, alpha),
            deck: interpolate_pose(a.deck, b.deck, alpha),
            wheels: std::array::from_fn(|i| interpolate_pose(a.wheels[i], b.wheels[i], alpha)),
        }),
        (_, curr) => curr,
    };

    let mut cargo_items = Vec::with_capacity(sim.cargo.len());
    for item in &sim.cargo {
        let w = if item.in_micro_world {
            sim.coord.micro_world.as_ref().unwrap_or(&sim.coord.macro_world)
        } else {
            &sim.coord.macro_world
        };
        if let Ok(p) = w.body_pose(item.body_id) {
            cargo_items.push(CargoVisualEntry {
                id: item.id,
                kind: item.kind,
                half_extents_m: item.kind.default_half_extents_m(),
                pose: Pose3dYup {
                    translation: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
                    rotation_xyzw: p.rot,
                },
            });
        }
    }
    cargo_vis.items = cargo_items;

    // Push unified HUD state.
    hud.control_mode = sim.control_mode;
    hud.active_skill = sim.last_skill.clone();
    hud.gait_state = sim.last_gait.clone();
    hud.speed_mps = sim.last_speed_mps;
    hud.up_z = sim.last_up_z;
    hud.com_height_m = sim.last_com_h_m;
    hud.variant_label = match sim.variant {
        GooseVariant::Light => "light".into(),
        GooseVariant::Heavy => "heavy".into(),
    };
    hud.perception_label = if sim.extero_perceptive {
        "PERCEPTIVE".into()
    } else {
        "BLIND".into()
    };
    hud.palette_label = palette.name().into();
    hud.macro_step_ms = sim.last_macro_ms;
    hud.micro_step_ms = sim.last_micro_ms;
    hud.fps = sim.fps_ema;
    hud.terrain = sim.last_terrain;
    hud.action_goal_status = sim.last_goal_status.clone();
    hud.derate_level = sim.last_derate.clone();
    hud.all_safe = sim.last_all_safe;
    hud.standup_retry_count = sim.last_standup_retry_count;
    hud.unstick_reflex_active = sim.last_unstick_reflex_active;
}

fn update_unified_camera(
    sim: NonSend<SimWorldState>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    mut rig: ResMut<CameraRig>,
    mut camera: Query<&mut Transform, With<UnifiedMainCamera>>,
) {
    if buttons.pressed(MouseButton::Right) || buttons.pressed(MouseButton::Middle) {
        rig.yaw -= motion.delta.x * 0.005;
        rig.pitch = (rig.pitch + motion.delta.y * 0.004).clamp(0.08, 1.30);
    }
    rig.distance = (rig.distance - scroll.delta.y * 0.25).clamp(0.55, 28.0);

    let goose_pos = sim
        .curr_goose_poses
        .first()
        .map_or(Vec3::ZERO, |p| Vec3::from_array(p.translation))
        + Vec3::new(0.0, 0.30, 0.0);
    let dozer_pos = Vec3::from_array(sim.curr_dozer.chassis.translation) + Vec3::new(0.0, 0.8, 0.0);

    let (target, dist) = match rig.mode {
        CameraMode::ChaseFollow => {
            if sim.control_mode == ControlMode::Bulldozer {
                (dozer_pos, rig.distance.max(7.5))
            } else if sim.demo_earthworks {
                // Frame full bulldozer + curved blade + deep trench + GPU clods with Goose clearly visible beside it.
                (dozer_pos.lerp(goose_pos, 0.36) + Vec3::new(0.0, -0.25, 0.0), rig.distance.max(12.2))
            } else {
                (goose_pos, rig.distance)
            }
        }
        CameraMode::FreeOrbit => {
            rig.orbit_target = rig.orbit_target.lerp(goose_pos, 0.02);
            (rig.orbit_target, rig.distance.max(5.5))
        }
        CameraMode::CloseInspection => (goose_pos, rig.distance.min(1.35)),
    };

    let offset = Vec3::new(
        rig.yaw.sin() * rig.pitch.cos(),
        rig.pitch.sin(),
        rig.yaw.cos() * rig.pitch.cos(),
    ) * dist;
    let eye = target + offset;
    for mut tf in &mut camera {
        tf.set_if_neq(Transform::from_translation(eye).looking_at(target, Vec3::Y));
    }
}

fn handle_auto_exit_and_screenshot(
    mut commands: Commands,
    time: Res<Time>,
    sim: NonSend<SimWorldState>,
    mut opts: ResMut<AppRuntimeOptions>,
    mut exit: MessageWriter<AppExit>,
) {
    let dt_s = time.delta_secs_f64();
    opts.elapsed_wall_s += dt_s;
    opts.rendered_frames += 1;
    if opts.rendered_frames > 2 && dt_s > 1e-6 {
        opts.frame_dts_ms.push((dt_s * 1000.0) as f32);
    }

    if let Some(shot_path) = opts.screenshot.clone()
        && !opts.screenshot_triggered
        && opts.rendered_frames >= 8
        && opts
            .auto_exit_s
            .is_none_or(|t| opts.elapsed_wall_s >= (t as f64 - 0.8).max(1.2))
    {
        if let Some(parent) = shot_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let done_flag = Arc::clone(&opts.screenshot_done);
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(shot_path))
            .observe(move |_: On<bevy::render::view::window::screenshot::ScreenshotCaptured>| {
                done_flag.store(true, Ordering::SeqCst);
            });
        opts.screenshot_triggered = true;
        opts.screenshot_sent_at_s = Some(opts.elapsed_wall_s);
    }

    if let Some(rec_dir) = opts.record_dir.clone() {
        if !opts.record_dir_created {
            let _ = std::fs::create_dir_all(&rec_dir);
            opts.record_dir_created = true;
        }
        let in_flight = opts.record_in_flight.load(Ordering::SeqCst);
        let timed_out = in_flight
            && opts
                .record_sent_at_s
                .is_some_and(|t0| opts.elapsed_wall_s - t0 > 2.0);
        if timed_out {
            opts.record_in_flight.store(false, Ordering::SeqCst);
        }
        let sim_t = sim.step_count as f64 * DT_MACRO_S;
        if opts.rendered_frames >= 12 && opts.elapsed_wall_s >= 0.6 && sim_t >= 0.04
            && !opts.record_in_flight.load(Ordering::SeqCst)
            && sim_t >= opts.next_record_sim_s
        {
            let frame_path = rec_dir.join(format!("frame_{:04}.png", opts.record_frame_idx));
            let busy_flag = Arc::clone(&opts.record_in_flight);
            busy_flag.store(true, Ordering::SeqCst);
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(frame_path))
                .observe(move |_: On<bevy::render::view::window::screenshot::ScreenshotCaptured>| {
                    busy_flag.store(false, Ordering::SeqCst);
                });
            opts.record_frame_idx += 1;
            opts.record_sent_at_s = Some(opts.elapsed_wall_s);
            opts.next_record_sim_s = sim_t + 1.0 / f64::from(opts.record_fps.max(1.0));
        }
    }

    if let Some(limit_s) = opts.auto_exit_s {
        let shot_ready = opts.screenshot.is_none()
            || opts.screenshot_done.load(Ordering::SeqCst)
            || opts
                .screenshot_sent_at_s
                .is_some_and(|t0| opts.elapsed_wall_s - t0 > 3.0);
        let rec_ready = opts.record_dir.is_none()
            || !opts.record_in_flight.load(Ordering::SeqCst)
            || opts
                .record_sent_at_s
                .is_some_and(|t0| opts.elapsed_wall_s - t0 > 2.0);
        let sim_t = sim.step_count as f64 * DT_MACRO_S;
        let reached_limit = if opts.record_dir.is_some() {
            sim_t >= f64::from(limit_s)
        } else {
            opts.elapsed_wall_s >= f64::from(limit_s)
        };
        if reached_limit && shot_ready && rec_ready {
            if !opts.perf_printed {
                opts.perf_printed = true;
                let mut sorted = opts.frame_dts_ms.clone();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let mean_dt_ms = if sorted.is_empty() {
                    0.0
                } else {
                    sorted.iter().sum::<f32>() / sorted.len() as f32
                };
                let fps_mean = if mean_dt_ms > 1e-4 {
                    1000.0 / mean_dt_ms
                } else {
                    0.0
                };
                let p95_ms = if sorted.is_empty() {
                    0.0
                } else {
                    let idx = ((sorted.len() - 1) as f32 * 0.95).round() as usize;
                    sorted[idx.min(sorted.len() - 1)]
                };
                let denom = sim.step_count.max(1) as f64;
                let macro_mean_ms = sim.macro_ms_sum / denom;
                let micro_mean_ms = sim.micro_ms_sum / denom;
                let goose_fwd_m = sim
                    .curr_goose_poses
                    .first()
                    .map_or(0.0, |p| p.translation[0] - sim.goose_start_x);
                println!(
                    "PERF_SUMMARY scene={} frames={} recorded_frames={} fps_mean={fps_mean:.1} frame_p95_ms={p95_ms:.2} macro_mean_ms={macro_mean_ms:.3} micro_mean_ms={micro_mean_ms:.3} spawned_grains={} awake_grains={} deposits={} goose_fwd_m={goose_fwd_m:.3} goose_up_z={:.4} standup_retry={}",
                    sim.scene.as_str(),
                    opts.rendered_frames,
                    opts.record_frame_idx,
                    sim.total_gpu_spawned,
                    sim.last_gpu_awake_grains,
                    sim.last_gpu_deposits,
                    sim.last_up_z,
                    sim.last_standup_retry_count,
                );
            }
            exit.write(AppExit::Success);
        }
    }
}

fn spawn_20t_truck(
    coord: &mut NestedPhysicsCoordinator,
    surface: &TerrainSurface,
) -> Result<TruckBodies, String> {
    let deck_shape = JoltShape::new_box([3.0, 0.20, 1.25], 0.01).map_err(|e| e.to_string())?;
    let wheel_shape = JoltShape::new_sphere(0.52).map_err(|e| e.to_string())?;
    // Match visual tire radius (0.52 m): wheel top (-0.75 + 0.52 = -0.23) stays 3 cm clear
    // below deck bottom (-0.20); wheel bottom (ground_y + 1.29 - 0.75 - 0.52 = ground_y + 0.02).
    // Outer north perimeter lane strictly outside obstacle course & bulldozer (x in [-10, +16], z in [-10, +14]).
    let start_x = -8.0_f64;
    let ground_y = surface.sample_height_at(start_x as f32, TRUCK_LANE_Z as f32) as f64;
    let base = [start_x, ground_y + 1.29, TRUCK_LANE_Z];
    let chassis = coord
        .macro_world
        .create_body(&JoltBodyDesc {
            shape: Some(deck_shape.clone()),
            pos: base,
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::MacroVehicle,
            mass_override: JoltMassOverride::ProvideMass { mass_kg: 18_000.0 },
            soil_footprint_area_m2: 15.0,
            friction: 0.50,
            allow_sleeping: false,
            ..JoltBodyDesc::default()
        })
        .map_err(|e| e.to_string())?;
    let wheel_offsets = [
        [2.0, -0.75, 1.05],
        [2.0, -0.75, -1.05],
        [-2.0, -0.75, 1.05],
        [-2.0, -0.75, -1.05],
    ];
    let mut wheels = [0u32; 4];
    for (i, off) in wheel_offsets.iter().enumerate() {
        let w_id = coord
            .macro_world
            .create_body(&JoltBodyDesc {
                shape: Some(wheel_shape.clone()),
                pos: [base[0] + off[0], base[1] + off[1], base[2] + off[2]],
                motion_type: JoltMotionType::Dynamic,
                object_layer: JoltObjectLayer::MacroVehicle,
                mass_override: JoltMassOverride::ProvideMass { mass_kg: 500.0 },
                soil_footprint_area_m2: 0.65,
                friction: 0.70,
                allow_sleeping: false,
                ..JoltBodyDesc::default()
            })
            .map_err(|e| e.to_string())?;
        let _ = coord.macro_world.create_hinge(&jolt_physics_minigame::JoltHingeDesc {
            body1: chassis,
            body2: w_id,
            pivot1: [off[0] as f32, off[1] as f32, off[2] as f32],
            pivot2: [0.0, 0.0, 0.0],
            axis1: [0.0, 0.0, 1.0],
            axis2: [0.0, 0.0, 1.0],
            limit_min: -std::f32::consts::PI,
            limit_max: std::f32::consts::PI,
            max_friction_torque: 20.0,
            enable_position_motor: false,
            ..Default::default()
        });
        wheels[i] = w_id;
    }
    let _ = coord.register_proxy(chassis, &deck_shape, 0.72, 0.0);
    Ok(TruckBodies {
        chassis,
        deck: chassis,
        wheels,
        driver: HeavyTruckDriver::new(
            HeavyTruckDriverConfig::default(),
            HeavyTruckDriverMode::CruiseForward,
        ),
        lane_dir: 1.0,
    })
}

fn read_truck_pose(
    world: &jolt_physics_minigame::JoltWorld,
    truck: &TruckBodies,
) -> Option<TruckVisualPose> {
    // soil_sim::truck_driver drives local +X while soil_visual truck mesh faces +Z -> rotate +90 deg Y.
    let align_z = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let to_pose = |p: JoltBodyPose| {
        let q = Quat::from_xyzw(p.rot[0], p.rot[1], p.rot[2], p.rot[3]).normalize() * align_z;
        Pose3dYup {
            translation: [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32],
            rotation_xyzw: q.to_array(),
        }
    };
    let chassis = to_pose(world.body_pose(truck.chassis).ok()?);
    let mut deck = to_pose(world.body_pose(truck.deck).ok()?);
    let deck_q = Quat::from_xyzw(
        deck.rotation_xyzw[0],
        deck.rotation_xyzw[1],
        deck.rotation_xyzw[2],
        deck.rotation_xyzw[3],
    );
    let deck_off = deck_q * Vec3::new(0.0, 0.22, -0.90);
    deck.translation[0] += deck_off.x;
    deck.translation[1] += deck_off.y;
    deck.translation[2] += deck_off.z;
    let mut wheels = [Pose3dYup::default(); 4];
    for (i, &wid) in truck.wheels.iter().enumerate() {
        wheels[i] = to_pose(world.body_pose(wid).ok()?);
    }
    Some(TruckVisualPose {
        chassis,
        deck,
        wheels,
    })
}

fn bulldozer_visual_pose(state: &BulldozerState, spec: &BulldozerSpec) -> BulldozerVisualPose {
    // soil_sim::bulldozer faces local -Z while soil_visual dozer mesh faces +Z -> flip 180 deg Y.
    let q_sim = Quat::from_rotation_y(state.yaw_rad);
    let align_flip = Quat::from_rotation_y(std::f32::consts::PI);
    let q_vis = q_sim * align_flip;
    let chassis_p = Vec3::from_array(state.pos_world);
    let arm_hinge = state.arm_hinge_rad(spec);
    let q_arm = q_vis * Quat::from_rotation_x(-arm_hinge);
    let arm_pivot_world = chassis_p + q_sim * Vec3::from_array(spec.arm_pivot_local);
    let blade = state.blade_frame(spec);
    // Matches soil_sim::bulldozer: total_yaw = yaw_rad - blade_angles_rad[1].
    let q_blade = q_vis * Quat::from_rotation_y(-state.blade_angles_rad[1]);
    BulldozerVisualPose {
        chassis: Pose3dYup {
            translation: chassis_p.to_array(),
            rotation_xyzw: q_vis.to_array(),
        },
        lift_arm: Pose3dYup {
            translation: arm_pivot_world.to_array(),
            rotation_xyzw: q_arm.to_array(),
        },
        blade: Pose3dYup {
            translation: [blade.edge_world[0], blade.edge_world[1] + 0.56, blade.edge_world[2]],
            rotation_xyzw: q_blade.to_array(),
        },
        left_track_travel_m: state.track_travel_m[0],
        right_track_travel_m: state.track_travel_m[1],
    }
}

fn apply_soil_grid_to_world(
    world: &mut jolt_physics_minigame::JoltWorld,
    terrain_body_id: JoltBodyId,
    params: &SoilGridParams,
) -> Result<(), String> {
    world
        .set_soil_grid(&JoltSoilGridConfig {
            terrain_body_id: Some(terrain_body_id),
            origin_x: params.origin_x,
            origin_z: params.origin_z,
            cell_size: params.cell_size,
            cells_x: params.cells_x,
            cells_z: params.cells_z,
            max_pressure_pa: Some(params.max_pressure_pa.clone()),
            stiffness_pa_per_m: Some(params.stiffness_pa_per_m.clone()),
            damping_pa_s_per_m: Some(params.damping_pa_s_per_m.clone()),
            default_max_pressure_pa: params.default_max_pressure_pa,
            default_stiffness_pa_per_m: params.default_stiffness_pa_per_m,
            default_damping_pa_s_per_m: params.default_damping_pa_s_per_m,
            default_footprint_area_m2: params.default_footprint_area_m2,
        })
        .map_err(|e| format!("failed to attach soil grid: {e}"))
}

fn extract_goose_poses(st: &jolt_physics_minigame::ffi::SaiJoltArticulationState) -> Vec<Pose3dYup> {
    let n = (st.num_bodies as usize).min(st.body_poses.len());
    (0..n)
        .map(|i| Pose3dYup {
            translation: [
                st.body_poses[i].pos[0] as f32,
                st.body_poses[i].pos[1] as f32,
                st.body_poses[i].pos[2] as f32,
            ],
            rotation_xyzw: st.body_poses[i].rot,
        })
        .collect()
}

fn interpolate_pose(a: Pose3dYup, b: Pose3dYup, alpha: f32) -> Pose3dYup {
    let pa = Vec3::from_array(a.translation);
    let pb = Vec3::from_array(b.translation);
    let qa = Quat::from_xyzw(a.rotation_xyzw[0], a.rotation_xyzw[1], a.rotation_xyzw[2], a.rotation_xyzw[3]);
    let qb = Quat::from_xyzw(b.rotation_xyzw[0], b.rotation_xyzw[1], b.rotation_xyzw[2], b.rotation_xyzw[3]);
    let q = if qa.length_squared() > 1e-8 && qb.length_squared() > 1e-8 {
        qa.normalize().slerp(qb.normalize(), alpha)
    } else {
        Quat::IDENTITY
    };
    Pose3dYup {
        translation: pa.lerp(pb, alpha).to_array(),
        rotation_xyzw: q.to_array(),
    }
}

fn summarize_scan(scan: &[f32; V3_HEIGHT_SCAN_DIM], valid: bool) -> UnifiedHudTerrainSummary {
    if !valid {
        return UnifiedHudTerrainSummary {
            ahead_max_step_m: 0.0,
            ahead_min_drop_m: 0.0,
            slope_deg: 0.0,
            extero_valid: false,
        };
    }
    let mut ahead_max = -1.0_f32;
    let mut ahead_min = 1.0_f32;
    for ix in 7..13 {
        for iy in 3..8 {
            let v = scan[ix * V3_HEIGHT_SCAN_NY + iy];
            if v.is_finite() {
                ahead_max = ahead_max.max(v);
                ahead_min = ahead_min.min(v);
            }
        }
    }
    let near = scan[6 * V3_HEIGHT_SCAN_NY + 5];
    let far = scan[12 * V3_HEIGHT_SCAN_NY + 5];
    let slope_deg = ((far - near) / 0.60).atan().to_degrees();
    UnifiedHudTerrainSummary {
        ahead_max_step_m: ahead_max.max(0.0),
        ahead_min_drop_m: ahead_min.min(0.0),
        slope_deg,
        extero_valid: true,
    }
}

fn build_scan_hit_points_yup(
    root_pos_engine: [f64; 3],
    root_rot_src_wxyz: [f32; 4],
    scan: &[f32; V3_HEIGHT_SCAN_DIM],
    valid: bool,
) -> Vec<([f32; 3], f32)> {
    if !valid {
        return Vec::new();
    }
    let yaw = yaw_from_source_quat_wxyz(root_rot_src_wxyz);
    let root_src_xy = [root_pos_engine[0] as f32, -root_pos_engine[2] as f32];
    let pts_src = v3_height_scan_points_world(root_src_xy, yaw);
    let mut out = Vec::with_capacity(V3_HEIGHT_SCAN_DIM);
    for (i, &[sx, sy]) in pts_src.iter().enumerate() {
        let rel = scan[i];
        if !rel.is_finite() {
            continue;
        }
        let wy = root_pos_engine[1] as f32 + rel;
        // Source Z-up (sx, sy, wy) -> Engine Y-up (sx, wy, -sy).
        out.push(([sx, wy, -sy], rel));
    }
    out
}

fn find_foot_body_indices(bundle: &GooseBundle) -> [Option<usize>; 2] {
    let mut left = None;
    let mut right = None;
    for (idx, b) in bundle.bodies.iter().enumerate() {
        let name = b.name.to_ascii_lowercase();
        let is_foot = name.contains("foot") || name.contains("sole") || name.contains("ankle");
        if !is_foot {
            continue;
        }
        if name.contains("left") || name.starts_with("l_") {
            left = Some(idx);
        } else if name.contains("right") || name.starts_with("r_") {
            right = Some(idx);
        }
    }
    [left, right]
}

fn blade_rotation_quat(state: &BulldozerState) -> Quat {
    Quat::from_rotation_y(state.yaw_rad - state.blade_angles_rad[1]).normalize()
}

fn soil_material_from_id(id: u32) -> SoilMaterial {
    match id {
        2 => SoilMaterial::Clay,
        3 | 1 => SoilMaterial::Sand,
        4 => SoilMaterial::Gravel,
        _ => SoilMaterial::Dirt,
    }
}

fn spawn_order_to_gpu_grain(o: &GrainSpawnOrder) -> GpuGrainState {
    let mat = soil_material_from_id(o.ids[2]);
    let density = mat.spec().density_kg_m3.max(1_000.0);
    let vol_m3 = (o.ids[3].max(1) as f32) * 1.25e-6;
    let mass_kg = (vol_m3 * density).max(0.20);
    GpuGrainState {
        pos_radius: o.at_radius,
        vel_mass: [o.extra[0], o.extra[1], o.extra[2], mass_kg],
        start_substep: [o.at_radius[0], o.at_radius[1], o.at_radius[2], 0.0],
        spin_angle: [0.0; 4],
        tag: [o.ids[1], o.ids[2], 0, 0],
        law: o.law,
        aux: [0.0, o.extra[3], 0.0, 10.0],
        burial: [0.0; 4],
        still_ref: [o.at_radius[0], 0.0, o.at_radius[2], 0.0],
    }
}

fn build_blade_tool_descriptor(
    prev: &BladeFrame,
    curr: &BladeFrame,
    prev_rot: Quat,
    curr_rot: Quat,
    state: &BulldozerState,
    spec: &BulldozerSpec,
) -> GrainToolDescriptor {
    let rel_rot = (prev_rot * curr_rot.conjugate()).normalize();
    GrainToolDescriptor {
        kind: GrainToolKind::DozerBlade,
        edge_world: curr.edge_world,
        right_world: curr.right_world,
        up_world: curr.up_world,
        front_world: curr.front_world,
        motion_world: [
            curr.edge_world[0] - prev.edge_world[0],
            curr.edge_world[1] - prev.edge_world[1],
            curr.edge_world[2] - prev.edge_world[2],
        ],
        size: [
            spec.blade_width_m * 0.5,
            spec.blade_height_m,
            spec.blade_depth_m.max(0.08),
        ],
        prev_rel_rot_xyzw: rel_rot.to_array(),
        friction: 0.24,
        restitution: 0.05,
        tread_speed_mps: 0.5 * (state.track_cmd_mps[0] + state.track_cmd_mps[1]),
        mass_kg: spec.chassis_mass_kg,
    }
}

fn build_foot_tool_descriptor(
    prev_pos: [f32; 3],
    curr_pose: &Pose3dYup,
    robot_mass_kg: f32,
) -> GrainToolDescriptor {
    let q = Quat::from_xyzw(
        curr_pose.rotation_xyzw[0],
        curr_pose.rotation_xyzw[1],
        curr_pose.rotation_xyzw[2],
        curr_pose.rotation_xyzw[3],
    )
    .normalize();
    GrainToolDescriptor {
        kind: GrainToolKind::LightRobot,
        edge_world: curr_pose.translation,
        right_world: (q * Vec3::X).to_array(),
        up_world: (q * Vec3::Y).to_array(),
        front_world: (q * Vec3::NEG_Z).to_array(),
        motion_world: [
            curr_pose.translation[0] - prev_pos[0],
            curr_pose.translation[1] - prev_pos[1],
            curr_pose.translation[2] - prev_pos[2],
        ],
        size: [0.075, 0.035, 0.11],
        prev_rel_rot_xyzw: [0.0, 0.0, 0.0, 1.0],
        friction: 0.72,
        restitution: 0.05,
        tread_speed_mps: 0.0,
        mass_kg: robot_mass_kg.max(1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulldozer_visual_blade_yaw_matches_sim_frame_sign() {
        let spec = BulldozerSpec::default();
        let mut st = BulldozerState::spawn_at([0.0, 0.0], 0.0, 0.35, &spec);
        st.blade_angles_rad[1] = 0.28;
        let frame = st.blade_frame(&spec);
        let vis = bulldozer_visual_pose(&st, &spec);
        let q_blade = Quat::from_xyzw(
            vis.blade.rotation_xyzw[0],
            vis.blade.rotation_xyzw[1],
            vis.blade.rotation_xyzw[2],
            vis.blade.rotation_xyzw[3],
        );
        // Visual blade local forward is +Z (flipped PI from sim -Z).
        let vis_front = q_blade * Vec3::Z;
        let sim_front = Vec3::from_array(frame.front_world);
        assert!(
            (vis_front - sim_front).length() < 1e-5,
            "visual blade front {vis_front:?} != sim front {sim_front:?}"
        );
    }

    #[test]
    fn bulldozer_steer_sign_matches_key_a_left_key_d_right() {
        let spec = BulldozerSpec::default();
        let mut left = BulldozerState::spawn_at([0.0, 0.0], 0.0, 0.0, &spec);
        let mut right = BulldozerState::spawn_at([0.0, 0.0], 0.0, 0.0, &spec);
        for _ in 0..20 {
            left.advance(
                BulldozerControls {
                    drive: 1.0,
                    steer: -1.0, // KeyA
                    ..Default::default()
                },
                0.02,
                &spec,
            );
            right.advance(
                BulldozerControls {
                    drive: 1.0,
                    steer: 1.0, // KeyD
                    ..Default::default()
                },
                0.02,
                &spec,
            );
        }
        assert!(left.blade_frame(&spec).front_world[0] < -0.05, "KeyA must turn left (-X)");
        assert!(right.blade_frame(&spec).front_world[0] > 0.05, "KeyD must turn right (+X)");
    }

    #[test]
    fn playground_course_wedges_have_outward_ccw_normals_and_truck_lane_is_clear() {
        let course = build_jolt_playground_course();
        assert_eq!(course.wedges.len(), 4);
        for w in &course.wedges {
            let verts = wedge_vertices_yup(*w);
            let centroid = verts
                .iter()
                .fold(Vec3::ZERO, |acc, v| acc + Vec3::from_array(*v))
                / (verts.len() as f32);
            let idx = wedge_indices_ccw(*w);
            for tri in idx.chunks_exact(3) {
                let p0 = Vec3::from_array(verts[tri[0] as usize]);
                let p1 = Vec3::from_array(verts[tri[1] as usize]);
                let p2 = Vec3::from_array(verts[tri[2] as usize]);
                let n = (p1 - p0).cross(p2 - p0);
                let tri_center = (p0 + p1 + p2) / 3.0;
                assert!(
                    n.dot(tri_center - centroid) > 0.0,
                    "inward winding on {} tri {:?}",
                    w.name,
                    tri
                );
            }
        }
        // Truck lane envelope (chassis half-width 1.25 m) stays strictly outside z in [-10, +14].
        assert!(TRUCK_LANE_Z + 1.25 < -10.0);
        // Bulldozer earthworks spawn (z = 7.6, blade half-width 2.04) stays clear of Gap Bridges (z <= 3.9).
        assert!(7.6 - 2.04 > 3.9);
    }

    #[test]
    fn tab_toggles_goose_and_bulldozer_two_way_and_w_resumes_goose_motion() {
        let mut mode = ControlMode::Goose3C;
        let mut stand_hold = true;

        // First Tab: Goose3C -> Bulldozer
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::Tab);
        apply_mode_switch_keys(&keys, &mut mode, &mut stand_hold);
        assert_eq!(mode, ControlMode::Bulldozer);
        assert!(stand_hold);

        // Second Tab: Bulldozer -> Goose3C (never FreeEdit!), clearing stand_hold latch.
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::Tab);
        apply_mode_switch_keys(&keys, &mut mode, &mut stand_hold);
        assert_eq!(mode, ControlMode::Goose3C);
        assert!(!stand_hold);

        // Holding W immediately produces forward velocity.
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::KeyW);
        let (vx, vy, vyaw, sprint) = compute_goose_3c_inputs(&keys, &mut stand_hold);
        assert!(vx > 0.4, "expected forward vx after Tab->Bulldozer->Tab, got {vx}");
        assert_eq!((vy, vyaw, sprint), (0.0, 0.0, false));
        assert!(!stand_hold);

        // F3 toggles FreeEdit independently, and Tab from FreeEdit returns directly to Goose3C.
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::F3);
        apply_mode_switch_keys(&keys, &mut mode, &mut stand_hold);
        assert_eq!(mode, ControlMode::FreeEdit);
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::Tab);
        apply_mode_switch_keys(&keys, &mut mode, &mut stand_hold);
        assert_eq!(mode, ControlMode::Goose3C);
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::F3);
        apply_mode_switch_keys(&keys, &mut mode, &mut stand_hold);
        assert_eq!(mode, ControlMode::FreeEdit);
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::F3);
        apply_mode_switch_keys(&keys, &mut mode, &mut stand_hold);
        assert_eq!(mode, ControlMode::Goose3C);
    }

    #[test]
    fn bulldozer_controls_match_dirttown_r9_bindings() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::KeyW);
        keys.press(KeyCode::ArrowUp);
        keys.press(KeyCode::ArrowRight);
        keys.press(KeyCode::KeyE);
        keys.press(KeyCode::Space);
        let ctrl = compute_bulldozer_controls(&keys, false);
        assert_eq!(ctrl.drive, 1.0);
        assert_eq!(ctrl.lift, -1.0, "ArrowUp must lower blade (dirtTown R9)");
        assert_eq!(ctrl.angle, 1.0);
        assert_eq!(ctrl.tilt, 1.0);
        assert_eq!(ctrl.brake, 1.0);
    }
}
