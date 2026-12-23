//! Engine-agnostic Bevy 0.20.1 URI visuals for dynamic chunked terrain,
//! heavy engineering vehicles (bulldozer + 20t articulated flatbed truck),
//! 3-color Goose cargo props, and the M3-ready GPU grain rendering hook.
//!
//! Uses only pure snapshot resources (`TerrainVisualGrid`, `VehicleVisualFrame`,
//! `CargoVisualFrame`, `GrainVisualState`) and existing `StationMaterial` +
//! `InkMaterial` outlines. Zero physics or `soil_sim` crate dependencies.

use std::collections::{HashMap, HashSet};

use bevy::{
    asset::RenderAssetUsages,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::Face,
    transform::TransformSystems,
};
use serde::{Deserialize, Serialize};

use crate::{
    StationScene,
    geometry::StationLayout,
    material::{InkMaterial, StationEnamel, StationMaterial},
};

/// Number of terrain chunks per yard side (`384 / 32 = 12`).
pub const TERRAIN_CHUNKS_PER_SIDE: usize = 12;
/// Vertices per terrain chunk edge (`32` cells + `1` seam vertex = `33`).
pub const TERRAIN_CHUNK_VERTS_PER_SIDE: usize = 33;
/// Total vertices in a standard terrain chunk (`33 * 33 = 1089`).
pub const TERRAIN_CHUNK_VERTEX_COUNT: usize =
    TERRAIN_CHUNK_VERTS_PER_SIDE * TERRAIN_CHUNK_VERTS_PER_SIDE;
/// Default M3 GPU grain storage slot capacity (matches unified plan).
pub const DEFAULT_GRAIN_GPU_CAPACITY: u32 = 524_288;
/// Bulldozer track shoe visual count per side (wraps rollers + sprockets smoothly).
const TRACK_LUG_COUNT_PER_SIDE: usize = 24;
/// Straight ground-contact run length of each track (m, matching dirtTown R9).
const TRACK_STRAIGHT_LEN_M: f32 = 3.116;
/// Sprocket/idler outer pitch radius (m, matching dirtTown R9).
const TRACK_ARC_RADIUS_M: f32 = 0.397;
/// Full track loop perimeter (m).
const TRACK_LOOP_LEN_M: f32 =
    2.0 * (TRACK_STRAIGHT_LEN_M + std::f32::consts::PI * TRACK_ARC_RADIUS_M);

/// Pure rigid pose in Bevy right-handed Y-up coordinates (`rot = [x, y, z, w]`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose3dYup {
    pub translation: [f32; 3],
    pub rotation_xyzw: [f32; 4],
}

impl Default for Pose3dYup {
    fn default() -> Self {
        Self {
            translation: [0.0, 0.0, 0.0],
            rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl Pose3dYup {
    #[must_use]
    pub fn to_transform(self) -> Option<Transform> {
        if !self.translation.iter().all(|v| v.is_finite())
            || !self.rotation_xyzw.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let q = Quat::from_xyzw(
            self.rotation_xyzw[0],
            self.rotation_xyzw[1],
            self.rotation_xyzw[2],
            self.rotation_xyzw[3],
        );
        if q.length_squared() < 1e-8 {
            return None;
        }
        Some(Transform {
            translation: Vec3::from_array(self.translation),
            rotation: q.normalize(),
            scale: Vec3::ONE,
        })
    }
}

// ---------------------------------------------------------------------------
// 1. Dynamic Chunked Terrain Visual
// ---------------------------------------------------------------------------

/// Incremental mesh payload for one `32x32`-cell (`33x33`-vertex) terrain chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainChunkUpdate {
    pub chunk_x: usize,
    pub chunk_z: usize,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub vertex_colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

impl TerrainChunkUpdate {
    /// Validate chunk coordinates, attribute counts, finiteness, and index bounds.
    pub fn validate(&self) -> Result<(), String> {
        if self.chunk_x >= TERRAIN_CHUNKS_PER_SIDE || self.chunk_z >= TERRAIN_CHUNKS_PER_SIDE {
            return Err(format!(
                "terrain chunk ({}, {}) out of bounds (< {TERRAIN_CHUNKS_PER_SIDE})",
                self.chunk_x, self.chunk_z
            ));
        }
        let n = self.positions.len();
        if n == 0 {
            return Err("terrain chunk has zero vertices".into());
        }
        if self.normals.len() != n || self.vertex_colors.len() != n {
            return Err(format!(
                "terrain chunk attribute mismatch: pos={n}, norm={}, color={}",
                self.normals.len(),
                self.vertex_colors.len()
            ));
        }
        if self.indices.is_empty() || self.indices.len() % 3 != 0 {
            return Err(format!(
                "terrain chunk index count {} is empty or not divisible by 3",
                self.indices.len()
            ));
        }
        if !self.positions.iter().flatten().all(|v| v.is_finite())
            || !self.normals.iter().flatten().all(|v| v.is_finite())
            || !self.vertex_colors.iter().flatten().all(|v| v.is_finite())
        {
            return Err("terrain chunk contains non-finite vertex attributes".into());
        }
        if let Some(&bad) = self.indices.iter().find(|&&idx| idx as usize >= n) {
            return Err(format!("terrain chunk index {bad} >= vertex count {n}"));
        }
        Ok(())
    }

    fn linear_colors(&self, colors_are_srgb: bool) -> Vec<[f32; 4]> {
        if !colors_are_srgb {
            return self.vertex_colors.clone();
        }
        self.vertex_colors
            .iter()
            .map(|&[r, g, b, a]| {
                let lin = Color::srgba(r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), a.clamp(0.0, 1.0))
                    .to_linear();
                [lin.red, lin.green, lin.blue, lin.alpha]
            })
            .collect()
    }

    fn apply_to_mesh(&self, mesh: &mut Mesh, colors_are_srgb: bool) {
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.linear_colors(colors_are_srgb));
        mesh.insert_indices(Indices::U32(self.indices.clone()));
    }
}

/// Queue and telemetry resource driving in-place updates of dirty terrain chunks.
#[derive(Resource, Debug, Clone)]
pub struct TerrainVisualGrid {
    pub enabled: bool,
    /// When `true` (default, matching `soil_sim`), input `vertex_colors` are converted sRGB -> linear.
    pub srgb_vertex_colors: bool,
    pub uploaded_chunk_count: u64,
    pub rejected_chunk_count: u64,
    pub last_uploaded_chunks: Vec<(usize, usize)>,
    pending: Vec<TerrainChunkUpdate>,
}

impl Default for TerrainVisualGrid {
    fn default() -> Self {
        Self {
            enabled: true,
            srgb_vertex_colors: true,
            uploaded_chunk_count: 0,
            rejected_chunk_count: 0,
            last_uploaded_chunks: Vec::new(),
            pending: Vec::new(),
        }
    }
}

impl TerrainVisualGrid {
    /// Queue a dirty chunk update; applied in-place on the next `Update` tick.
    pub fn push_chunk_update(&mut self, update: TerrainChunkUpdate) {
        self.pending.push(update);
    }

    /// Pending chunk update count not yet uploaded to `Assets<Mesh>`.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Drain pending updates (used internally by `apply_terrain_chunk_updates`).
    pub fn drain_pending(&mut self) -> Vec<TerrainChunkUpdate> {
        std::mem::take(&mut self.pending)
    }
}

/// Marker component attached to each spawned dynamic terrain chunk entity.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TerrainChunkEntity {
    pub chunk_x: usize,
    pub chunk_z: usize,
}

#[derive(Resource, Default)]
struct TerrainChunkHandles {
    material: Option<Handle<StandardMaterial>>,
    chunks: HashMap<(usize, usize), (Entity, Handle<Mesh>)>,
}

// ---------------------------------------------------------------------------
// 2. Multi-Body Bulldozer, 20t Truck & 3-Color Cargo Visuals
// ---------------------------------------------------------------------------

/// Read-only world poses and track travel for the `19.17 t` multi-body bulldozer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BulldozerVisualPose {
    pub chassis: Pose3dYup,
    pub lift_arm: Pose3dYup,
    pub blade: Pose3dYup,
    pub left_track_travel_m: f32,
    pub right_track_travel_m: f32,
}

/// Read-only world poses for the `20 t` flatbed truck and its 4 wheels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TruckVisualPose {
    pub chassis: Pose3dYup,
    pub deck: Pose3dYup,
    pub wheels: [Pose3dYup; 4],
}

/// Read-only resource supplying bulldozer & truck world poses each frame.
#[derive(Resource, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VehicleVisualFrame {
    pub bulldozer: Option<BulldozerVisualPose>,
    pub truck: Option<TruckVisualPose>,
}

/// Cargo box colorway matching `GooseCargoKind` (`standard`, `blue`, `red`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CargoVisualKind {
    #[default]
    Standard,
    Blue,
    Red,
}

impl CargoVisualKind {
    #[must_use]
    pub const fn default_half_extents_m(self) -> [f32; 3] {
        match self {
            Self::Standard => [0.055, 0.045, 0.055],
            Self::Blue => [0.050, 0.040, 0.050],
            Self::Red => [0.060, 0.035, 0.050],
        }
    }

    #[must_use]
    pub fn color(self) -> Color {
        match self {
            Self::Standard => Color::srgb(0.851, 0.608, 0.220), // warm ochre-amber
            Self::Blue => Color::srgb(0.184, 0.494, 0.769),     // crisp cobalt
            Self::Red => Color::srgb(0.820, 0.290, 0.231),      // terracotta signal red
        }
    }
}

/// One visible cargo box snapshot keyed by persistent `id`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CargoVisualEntry {
    pub id: u64,
    pub kind: CargoVisualKind,
    pub half_extents_m: [f32; 3],
    pub pose: Pose3dYup,
}

/// Read-only list of dynamic cargo boxes rendered in the scene.
#[derive(Resource, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CargoVisualFrame {
    pub items: Vec<CargoVisualEntry>,
}

#[derive(Component)]
struct BulldozerChassisRoot;
#[derive(Component)]
struct BulldozerLiftArmRoot;
#[derive(Component)]
struct BulldozerBladeRoot;
#[derive(Component)]
struct BulldozerTrackLug {
    side: i8, // -1 left, +1 right
    slot: usize,
}
#[derive(Component)]
struct BulldozerCylinderBarrel {
    side: i8,
}
#[derive(Component)]
struct BulldozerCylinderRod {
    side: i8,
}
#[derive(Component)]
struct TruckChassisRoot;
#[derive(Component)]
struct TruckDeckRoot;
#[derive(Component)]
struct TruckWheelRoot(usize);
#[derive(Component)]
struct CargoBoxRoot(u64);

#[derive(Resource)]
struct VehicleAndCargoHandles {
    cargo_mesh: Handle<Mesh>,
    cargo_standard: Handle<StationMaterial>,
    cargo_blue: Handle<StationMaterial>,
    cargo_red: Handle<StationMaterial>,
    ink: Handle<InkMaterial>,
    cargo_entities: HashMap<u64, (Entity, CargoVisualKind)>,
}

impl VehicleAndCargoHandles {
    fn cargo_material(&self, kind: CargoVisualKind) -> &Handle<StationMaterial> {
        match kind {
            CargoVisualKind::Standard => &self.cargo_standard,
            CargoVisualKind::Blue => &self.cargo_blue,
            CargoVisualKind::Red => &self.cargo_red,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. M3-Ready GPU Grain Rendering Hook
// ---------------------------------------------------------------------------

/// Compact GPU-ready instance payload for one soil grain (`32 B` stride).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrainVisualInstance {
    /// `[x, y, z, radius_m]` in Bevy Y-up world space.
    pub pos_radius: [f32; 4],
    /// `[r, g, b, material_id]` (`dirtTown`/`soil_sim` ids: `0=Dirt, 2=Clay, 3=Sand, 4=Gravel`).
    pub color_mat: [f32; 4],
}

/// Resource bridging M1/M2 CPU fallback display and M3 zero-copy `wgpu 30` grain buffer binding.
#[derive(Resource, Debug, Clone)]
pub struct GrainVisualState {
    pub active_count: u32,
    pub capacity: u32,
    /// Set `true` in M3 when the custom `RenderApp` `soil.wgsl` compute/instancing node owns display.
    pub using_gpu_buffer: bool,
    /// Optional CPU fallback instances drawn via Gizmos only when `!using_gpu_buffer`.
    pub cpu_instances: Vec<GrainVisualInstance>,
    /// Upper bound on CPU fallback gizmo spheres per frame.
    pub max_fallback_instances: usize,
}

impl Default for GrainVisualState {
    fn default() -> Self {
        Self {
            active_count: 0,
            capacity: DEFAULT_GRAIN_GPU_CAPACITY,
            using_gpu_buffer: false,
            cpu_instances: Vec::new(),
            max_fallback_instances: 2048,
        }
    }
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

/// Registers dynamic terrain chunks, bulldozer, 20t flatbed truck, cargo boxes,
/// and M3 grain visualization hook using Windpass URI `StationMaterial` + `InkMaterial`.
pub struct SoilAndVehiclesVisualPlugin;

impl Plugin for SoilAndVehiclesVisualPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<MaterialPlugin<StationMaterial>>() {
            app.add_plugins(MaterialPlugin::<StationMaterial>::default());
        }
        if !app.is_plugin_added::<MaterialPlugin<InkMaterial>>() {
            app.add_plugins(MaterialPlugin::<InkMaterial>::default());
        }
        app.init_resource::<TerrainVisualGrid>()
            .init_resource::<TerrainChunkHandles>()
            .init_resource::<VehicleVisualFrame>()
            .init_resource::<CargoVisualFrame>()
            .init_resource::<GrainVisualState>()
            .add_systems(Startup, setup_vehicles_and_cargo)
            .add_systems(Update, (apply_terrain_chunk_updates, sync_cargo_visuals))
            .add_systems(
                PostUpdate,
                (
                    sync_vehicle_visuals.before(TransformSystems::Propagate),
                    draw_grain_fallback_gizmos.after(TransformSystems::Propagate),
                ),
            );
    }
}

fn neutral_station_layout() -> StationLayout {
    StationLayout {
        identity: "soil_visual_standalone".into(),
        revision: 1,
        plaza: [0.0; 4],
        loop_center_radii: [0.0, 0.0, 1.0, 1.0],
        loop_width: 0.0,
        berth: [0.0; 4],
        skills: [0.0; 4],
        safe_points: Vec::new(),
        paths: Vec::new(),
        cameras: Vec::new(),
        zones: Vec::new(),
        ridge_waypoints: vec![[0.0; 3]; 4],
        ridge_width: 0.0,
        ridge_grade_plane: [0.0; 3],
        fixtures: Vec::new(),
        graphics: Vec::new(),
    }
}

fn make_uri_material(
    base_color: Color,
    roughness: f32,
    metallic: f32,
    reflectance: f32,
    hatch: f32,
    layout: &StationLayout,
) -> StationMaterial {
    StationMaterial {
        base: StandardMaterial {
            base_color,
            perceptual_roughness: roughness,
            metallic,
            reflectance,
            cull_mode: Some(Face::Back),
            ..default()
        },
        extension: StationEnamel::new(0, layout).with_hatch_strength(hatch),
    }
}

fn spawn_inked_part(
    commands: &mut Commands,
    parent: Entity,
    name: &'static str,
    mesh: Handle<Mesh>,
    material: Handle<StationMaterial>,
    ink: Handle<InkMaterial>,
    local_transform: Transform,
) {
    let body = commands
        .spawn((
            Name::new(name),
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material),
            local_transform,
        ))
        .id();
    let outline = commands
        .spawn((
            Mesh3d(mesh),
            MeshMaterial3d(ink),
            local_transform,
            NotShadowCaster,
            NotShadowReceiver,
        ))
        .id();
    commands.entity(parent).add_children(&[body, outline]);
}

fn setup_vehicles_and_cargo(
    mut commands: Commands,
    station_scene: Option<Res<StationScene>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
    mut materials: ResMut<Assets<StationMaterial>>,
    mut inks: ResMut<Assets<InkMaterial>>,
    mut chunk_handles: ResMut<TerrainChunkHandles>,
) {
    let neutral;
    let layout = if let Some(scene) = station_scene.as_deref() {
        &scene.0.layout
    } else {
        neutral = neutral_station_layout();
        &neutral
    };

    // Smooth matte PBR terrain material (bypasses StationEnamel 3-band toon quantization
    // so excavated trenches, berms, ruts, and slope normals display crisp 3D relief & shadows).
    chunk_handles.material = Some(std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.94,
        metallic: 0.0,
        reflectance: 0.05,
        cull_mode: Some(Face::Back),
        ..default()
    }));

    let ink = inks.add(InkMaterial::default().with_pixels(0.72));
    // Industrial dirtTown R9 bulldozer palette (#FFB51C paint, #E39312 gold, #FFCC47 rim, etc.).
    let dozer_yellow = materials.add(make_uri_material(
        Color::srgb(1.000, 0.710, 0.110),
        0.44,
        0.06,
        0.38,
        0.065,
        layout,
    ));
    let dozer_gold = materials.add(make_uri_material(
        Color::srgb(0.890, 0.576, 0.071),
        0.48,
        0.08,
        0.34,
        0.070,
        layout,
    ));
    let dozer_rim = materials.add(make_uri_material(
        Color::srgb(1.000, 0.800, 0.278),
        0.40,
        0.05,
        0.40,
        0.050,
        layout,
    ));
    let dark_steel = materials.add(make_uri_material(
        Color::srgb(0.137, 0.161, 0.192),
        0.58,
        0.28,
        0.36,
        0.055,
        layout,
    ));
    let matte_black = materials.add(make_uri_material(
        Color::srgb(0.082, 0.102, 0.125),
        0.72,
        0.15,
        0.22,
        0.045,
        layout,
    ));
    let track_frame_mat = materials.add(make_uri_material(
        Color::srgb(0.267, 0.243, 0.208),
        0.78,
        0.16,
        0.18,
        0.050,
        layout,
    ));
    let bright_steel = materials.add(make_uri_material(
        Color::srgb(0.584, 0.608, 0.608),
        0.34,
        0.72,
        0.62,
        0.040,
        layout,
    ));
    let worn_blade_steel = materials.add(make_uri_material(
        Color::srgb(0.643, 0.612, 0.541),
        0.46,
        0.55,
        0.50,
        0.045,
        layout,
    ));
    let lug_steel = materials.add(make_uri_material(
        Color::srgb(0.224, 0.212, 0.192),
        0.76,
        0.22,
        0.20,
        0.040,
        layout,
    ));
    let grouser_edge_mat = materials.add(make_uri_material(
        Color::srgb(0.451, 0.404, 0.333),
        0.66,
        0.35,
        0.28,
        0.030,
        layout,
    ));
    let cab_glass = materials.add(make_uri_material(
        Color::srgb(0.145, 0.278, 0.337),
        0.16,
        0.38,
        0.78,
        0.0,
        layout,
    ));
    let amber_beacon = materials.add(make_uri_material(
        Color::srgb(1.000, 0.494, 0.051),
        0.26,
        0.0,
        0.50,
        0.0,
        layout,
    ));
    let signal_red = materials.add(make_uri_material(
        Color::srgb(1.000, 0.282, 0.137),
        0.36,
        0.0,
        0.40,
        0.0,
        layout,
    ));
    let work_light_mat = materials.add(make_uri_material(
        Color::srgb(1.000, 0.937, 0.788),
        0.22,
        0.0,
        0.60,
        0.0,
        layout,
    ));
    let truck_cream = materials.add(make_uri_material(
        Color::srgb(0.910, 0.878, 0.808),
        0.50,
        0.0,
        0.32,
        0.07,
        layout,
    ));
    let truck_blue = materials.add(make_uri_material(
        Color::srgb(0.180, 0.427, 0.557),
        0.46,
        0.05,
        0.38,
        0.07,
        layout,
    ));

    // --- Bulldozer (19.17 t articulated dirtTown R9 geometry, +Z nose forward, ground at y=-0.94) ---
    let dozer_chassis = commands
        .spawn((
            Name::new("bulldozer/chassis"),
            BulldozerChassisRoot,
            Transform::default(),
            Visibility::Hidden,
        ))
        .id();
    // Main belly frame, fenders & running boards
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/belly",
        meshes.add(Cuboid::new(1.85, 0.87, 3.72)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, -0.06, 0.0),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/frame_belt",
        meshes.add(Cuboid::new(2.32, 0.28, 3.87)),
        dozer_gold.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.35, -0.07),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/cab_deck",
        meshes.add(Cuboid::new(2.55, 0.13, 2.00)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.53, -0.92),
    );
    // Tapered engine hood (+Z nose), upper rim & louvered radiator grille
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/hood",
        meshes.add(Cuboid::new(1.60, 0.89, 1.83)),
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.92, 1.03),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/hood_rim",
        meshes.add(Cuboid::new(1.67, 0.09, 1.85)),
        dozer_rim.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 1.39, 1.02),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/hood_cap",
        meshes.add(Cuboid::new(1.52, 0.045, 1.54)),
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 1.448, 1.10),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/radiator_frame",
        meshes.add(Cuboid::new(1.48, 0.86, 0.10)),
        matte_black.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.85, 1.98),
    );
    let slat_mesh = meshes.add(Cuboid::new(1.33, 0.026, 0.05));
    for i in 0..8 {
        commands.spawn((
            Mesh3d(slat_mesh.clone()),
            MeshMaterial3d(dark_steel.clone()),
            Transform::from_xyz(0.0, 0.54 + 0.088 * i as f32, 2.045),
            ChildOf(dozer_chassis),
        ));
    }
    // Operator cab: yellow lower skirt, dark ROPS frame, recessed tinted glass, roof canopy
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/cab_skirt",
        meshes.add(Cuboid::new(1.84, 0.39, 1.83)),
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.74, -0.74),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/cab_core",
        meshes.add(Cuboid::new(1.84, 1.54, 1.83)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 1.65, -0.74),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/cab_glass",
        meshes.add(Cuboid::new(1.875, 1.27, 1.875)),
        cab_glass.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 1.72, -0.74),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/cab_roof_trim",
        meshes.add(Cuboid::new(2.08, 0.14, 2.02)),
        matte_black.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 2.43, -0.75),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/cab_roof",
        meshes.add(Cuboid::new(2.14, 0.12, 2.06)),
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 2.55, -0.75),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/cab_roof_cap",
        meshes.add(Cuboid::new(2.00, 0.045, 1.92)),
        dozer_rim.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 2.63, -0.75),
    );
    // Window gaskets & ROPS corner pillars
    let gasket_mesh = meshes.add(Cuboid::new(1.92, 0.075, 0.055));
    for z in [0.208_f32, -1.694_f32] {
        commands.spawn((
            Mesh3d(gasket_mesh.clone()),
            MeshMaterial3d(matte_black.clone()),
            Transform::from_xyz(0.0, 1.105, z),
            ChildOf(dozer_chassis),
        ));
        commands.spawn((
            Mesh3d(gasket_mesh.clone()),
            MeshMaterial3d(matte_black.clone()),
            Transform::from_xyz(0.0, 2.327, z),
            ChildOf(dozer_chassis),
        ));
    }
    let pillar_mesh = meshes.add(Cuboid::new(0.11, 1.48, 0.105));
    let work_housing_mesh = meshes.add(Cuboid::new(0.34, 0.16, 0.18));
    let work_lens_mesh = meshes.add(Cuboid::new(0.265, 0.091, 0.025));
    let step_mesh = meshes.add(Cuboid::new(0.26, 0.055, 0.66));
    let mirror_arm_mesh = meshes.add(Cylinder::new(0.023, 0.40));
    let mirror_box_mesh = meshes.add(Cuboid::new(0.22, 0.34, 0.10));
    let handrail_v_mesh = meshes.add(Cylinder::new(0.032, 0.70));
    let handrail_h_mesh = meshes.add(Cylinder::new(0.032, 0.95));
    let louver_side_mesh = meshes.add(Cuboid::new(0.05, 0.45, 1.01));
    for s in [-1.0_f32, 1.0_f32] {
        for z in [0.16_f32, -0.57_f32, -1.655_f32] {
            commands.spawn((
                Mesh3d(pillar_mesh.clone()),
                MeshMaterial3d(matte_black.clone()),
                Transform::from_xyz(0.93 * s, 1.68, z),
                ChildOf(dozer_chassis),
            ));
        }
        // Front & rear cab work lights
        for z in [0.26_f32, -1.76_f32] {
            commands.spawn((
                Mesh3d(work_housing_mesh.clone()),
                MeshMaterial3d(matte_black.clone()),
                Transform::from_xyz(0.80 * s, 2.39, z),
                ChildOf(dozer_chassis),
            ));
            commands.spawn((
                Mesh3d(work_lens_mesh.clone()),
                MeshMaterial3d(work_light_mat.clone()),
                Transform::from_xyz(0.80 * s, 2.39, z + z.signum() * 0.098),
                ChildOf(dozer_chassis),
            ));
        }
        // Side mirrors & arms
        commands.spawn((
            Mesh3d(mirror_arm_mesh.clone()),
            MeshMaterial3d(dark_steel.clone()),
            Transform::from_xyz(1.16 * s, 2.25, 0.12)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
            ChildOf(dozer_chassis),
        ));
        commands.spawn((
            Mesh3d(mirror_box_mesh.clone()),
            MeshMaterial3d(matte_black.clone()),
            Transform::from_xyz(1.36 * s, 2.02, 0.11),
            ChildOf(dozer_chassis),
        ));
        // Rear fenders boarding steps & yellow grab rails
        for i in 0..3 {
            commands.spawn((
                Mesh3d(step_mesh.clone()),
                MeshMaterial3d(dark_steel.clone()),
                Transform::from_xyz(1.20 * s, 0.25 + i as f32 * 0.14, -0.47),
                ChildOf(dozer_chassis),
            ));
        }
        for z in [-0.96_f32, -1.91_f32] {
            commands.spawn((
                Mesh3d(handrail_v_mesh.clone()),
                MeshMaterial3d(dozer_rim.clone()),
                Transform::from_xyz(1.19 * s, 0.88, z),
                ChildOf(dozer_chassis),
            ));
        }
        commands.spawn((
            Mesh3d(handrail_h_mesh.clone()),
            MeshMaterial3d(dozer_rim.clone()),
            Transform::from_xyz(1.19 * s, 1.23, -1.435)
                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            ChildOf(dozer_chassis),
        ));
        // Engine bay side intake louvers
        commands.spawn((
            Mesh3d(louver_side_mesh.clone()),
            MeshMaterial3d(dark_steel.clone()),
            Transform::from_xyz(0.812 * s, 1.04, 1.18),
            ChildOf(dozer_chassis),
        ));
        // Chassis lift-cylinder upper mounting tower
        spawn_inked_part(
            &mut commands,
            dozer_chassis,
            if s < 0.0 {
                "bulldozer/cyl_tower_l"
            } else {
                "bulldozer/cyl_tower_r"
            },
            meshes.add(Cuboid::new(0.23, 0.65, 0.22)),
            dozer_gold.clone(),
            ink.clone(),
            Transform::from_xyz(0.90 * s, 0.70, 1.43),
        );
        // Trunnion pivot boss on track frame
        commands.spawn((
            Mesh3d(meshes.add(Cylinder::new(0.22, 0.26))),
            MeshMaterial3d(dozer_gold.clone()),
            Transform::from_xyz(1.615 * s, -0.44, 0.798)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
            ChildOf(dozer_chassis),
        ));
        commands.spawn((
            Mesh3d(meshes.add(Cylinder::new(0.125, 0.06))),
            MeshMaterial3d(dark_steel.clone()),
            Transform::from_xyz(1.76 * s, -0.44, 0.798)
                .with_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
            ChildOf(dozer_chassis),
        ));
    }
    // Rear counterweight / engine cowling, tail lights, drawbar hitch
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/rear_cowl",
        meshes.add(Cuboid::new(2.46, 0.81, 0.54)),
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.52, -1.96),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/rear_grille",
        meshes.add(Cuboid::new(1.94, 0.49, 0.045)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.60, -2.244),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/rear_bumper",
        meshes.add(Cuboid::new(2.05, 0.35, 0.42)),
        dozer_gold.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, -0.02, -2.11),
    );
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/tow_hitch",
        meshes.add(Cuboid::new(0.50, 0.26, 0.16)),
        matte_black.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.0, -2.34),
    );
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.061, 0.37))),
        MeshMaterial3d(bright_steel.clone()),
        Transform::from_xyz(0.0, 0.0, -2.46),
        ChildOf(dozer_chassis),
    ));
    let tail_mesh = meshes.add(Cuboid::new(0.14, 0.09, 0.03));
    for s in [-1.0_f32, 1.0_f32] {
        commands.spawn((
            Mesh3d(tail_mesh.clone()),
            MeshMaterial3d(signal_red.clone()),
            Transform::from_xyz(1.09 * s, 0.68, -2.26),
            ChildOf(dozer_chassis),
        ));
    }
    // Exhaust stack + bent cap, air pre-cleaner intake, roof amber beacon & whip antenna
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/exhaust",
        meshes.add(Cylinder::new(0.085, 1.01)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(-0.51, 1.905, 0.73),
    );
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.084, 0.22))),
        MeshMaterial3d(matte_black.clone()),
        Transform::from_xyz(-0.51, 2.46, 0.79)
            .with_rotation(Quat::from_rotation_x(0.65)),
        ChildOf(dozer_chassis),
    ));
    spawn_inked_part(
        &mut commands,
        dozer_chassis,
        "bulldozer/air_intake",
        meshes.add(Cylinder::new(0.123, 0.56)),
        matte_black.clone(),
        ink.clone(),
        Transform::from_xyz(0.53, 1.66, 0.72),
    );
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.158, 0.12))),
        MeshMaterial3d(track_frame_mat.clone()),
        Transform::from_xyz(0.53, 1.94, 0.72),
        ChildOf(dozer_chassis),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.135, 0.08))),
        MeshMaterial3d(matte_black.clone()),
        Transform::from_xyz(-0.52, 2.68, -1.19),
        ChildOf(dozer_chassis),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.105, 0.17))),
        MeshMaterial3d(amber_beacon),
        Transform::from_xyz(-0.52, 2.805, -1.19),
        ChildOf(dozer_chassis),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Cylinder::new(0.012, 0.62))),
        MeshMaterial3d(matte_black.clone()),
        Transform::from_xyz(0.69, 2.94, -1.35),
        ChildOf(dozer_chassis),
    ));

    // Twin track undercarriages (ground flush at y = -0.94 m, matching dirtTown R9).
    let track_core_mesh = meshes.add(Cuboid::new(0.63, 0.41, 3.28));
    let track_guard_mesh = meshes.add(Cuboid::new(0.72, 0.22, 3.28));
    let big_wheel_mesh = meshes.add(Cylinder::new(0.36, 0.74));
    let big_hub_mesh = meshes.add(Cylinder::new(0.295, 0.064));
    let road_wheel_mesh = meshes.add(Cylinder::new(0.214, 0.74));
    let road_hub_mesh = meshes.add(Cylinder::new(0.175, 0.064));
    let lug_mesh = meshes.add(Cuboid::new(0.83, 0.075, 0.24));
    let cleat_mesh = meshes.add(Cuboid::new(0.85, 0.042, 0.048));
    let axle_rot = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    for (side, x_off, name) in [
        (-1i8, -1.08_f32, "bulldozer/track_left"),
        (1i8, 1.08_f32, "bulldozer/track_right"),
    ] {
        let s = side as f32;
        spawn_inked_part(
            &mut commands,
            dozer_chassis,
            name,
            track_core_mesh.clone(),
            track_frame_mat.clone(),
            ink.clone(),
            Transform::from_xyz(x_off, -0.513, 0.0),
        );
        spawn_inked_part(
            &mut commands,
            dozer_chassis,
            if side < 0 {
                "bulldozer/track_guard_l"
            } else {
                "bulldozer/track_guard_r"
            },
            track_guard_mesh.clone(),
            dozer_gold.clone(),
            ink.clone(),
            Transform::from_xyz(x_off, -0.187, 0.0),
        );
        // 8 rollers/sprockets per side (front idler + rear drive sprocket + 6 road rollers)
        for j in 0..8 {
            let z = (j as f32 - 3.5) * 0.44514;
            let end = j == 0 || j == 7;
            let y = if end { -0.511 } else { -0.665 };
            commands.spawn((
                Mesh3d(if end {
                    big_wheel_mesh.clone()
                } else {
                    road_wheel_mesh.clone()
                }),
                MeshMaterial3d(matte_black.clone()),
                Transform::from_xyz(x_off, y, z).with_rotation(axle_rot),
                ChildOf(dozer_chassis),
            ));
            commands.spawn((
                Mesh3d(if end {
                    big_hub_mesh.clone()
                } else {
                    road_hub_mesh.clone()
                }),
                MeshMaterial3d(if end {
                    dozer_gold.clone()
                } else {
                    track_frame_mat.clone()
                }),
                Transform::from_xyz(x_off + 0.36 * s, y, z).with_rotation(axle_rot),
                ChildOf(dozer_chassis),
            ));
        }
        // Rolling grouser track shoes wrapping top, bottom & sprocket arcs
        for slot in 0..TRACK_LUG_COUNT_PER_SIDE {
            let lug = commands
                .spawn((
                    Name::new(format!("bulldozer/lug_{side}_{slot}")),
                    BulldozerTrackLug { side, slot },
                    Mesh3d(lug_mesh.clone()),
                    MeshMaterial3d(lug_steel.clone()),
                    lug_local_transform(side, slot, 0.0),
                    NotShadowCaster,
                    ChildOf(dozer_chassis),
                ))
                .id();
            commands.spawn((
                Mesh3d(cleat_mesh.clone()),
                MeshMaterial3d(grouser_edge_mat.clone()),
                Transform::from_xyz(0.0, 0.052, 0.025),
                NotShadowCaster,
                ChildOf(lug),
            ));
        }
    }

    // Live telescoping hydraulic lift cylinders (oriented chassis tower -> blade back every frame)
    let cyl_barrel_mesh = meshes.add(Cylinder::new(0.113, 1.0));
    let cyl_rod_mesh = meshes.add(Cylinder::new(0.062, 1.0));
    for side in [-1i8, 1i8] {
        commands.spawn((
            Name::new(format!("bulldozer/cyl_barrel_{side}")),
            BulldozerCylinderBarrel { side },
            Mesh3d(cyl_barrel_mesh.clone()),
            MeshMaterial3d(dozer_yellow.clone()),
            Transform::default(),
            Visibility::Hidden,
        ));
        commands.spawn((
            Name::new(format!("bulldozer/cyl_rod_{side}")),
            BulldozerCylinderRod { side },
            Mesh3d(cyl_rod_mesh.clone()),
            MeshMaterial3d(bright_steel.clone()),
            Transform::default(),
            Visibility::Hidden,
        ));
    }

    // Lift arm (3.62 m heavy push beams spanning chassis trunnion pivot to curved blade back)
    let dozer_arm = commands
        .spawn((
            Name::new("bulldozer/lift_arm"),
            BulldozerLiftArmRoot,
            Transform::default(),
            Visibility::Hidden,
        ))
        .id();
    let arm_beam = meshes.add(Cuboid::new(0.22, 0.23, 3.62));
    spawn_inked_part(
        &mut commands,
        dozer_arm,
        "bulldozer/arm_left",
        arm_beam.clone(),
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(-1.62, 0.0, 1.81),
    );
    spawn_inked_part(
        &mut commands,
        dozer_arm,
        "bulldozer/arm_right",
        arm_beam,
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(1.62, 0.0, 1.81),
    );
    spawn_inked_part(
        &mut commands,
        dozer_arm,
        "bulldozer/arm_cross",
        meshes.add(Cuboid::new(3.26, 0.16, 0.16)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.0, 3.52),
    );

    // Curved 4.08 m dirtTown R9 blade: steel moldboard, cutting edge + bolts, cheek plates, ribs & marker flags
    let dozer_blade = commands
        .spawn((
            Name::new("bulldozer/blade"),
            BulldozerBladeRoot,
            Transform::default(),
            Visibility::Hidden,
        ))
        .id();
    spawn_inked_part(
        &mut commands,
        dozer_blade,
        "bulldozer/blade_moldboard",
        meshes.add(build_curved_blade_mesh(4.08, 1.24, 0.30, 10)),
        worn_blade_steel,
        ink.clone(),
        Transform::IDENTITY,
    );
    spawn_inked_part(
        &mut commands,
        dozer_blade,
        "bulldozer/blade_top_guard",
        meshes.add(Cuboid::new(4.14, 0.10, 0.19)),
        dozer_rim.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.62, 0.0),
    );
    spawn_inked_part(
        &mut commands,
        dozer_blade,
        "bulldozer/blade_rear_beam",
        meshes.add(Cuboid::new(4.06, 0.23, 0.19)),
        dozer_yellow.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, -0.02, -0.148),
    );
    spawn_inked_part(
        &mut commands,
        dozer_blade,
        "bulldozer/blade_edge",
        meshes.add(Cuboid::new(4.11, 0.152, 0.092)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, -0.52, 0.065),
    );
    let bolt_mesh = meshes.add(Cylinder::new(0.022, 0.035));
    for i in -7..=7 {
        commands.spawn((
            Mesh3d(bolt_mesh.clone()),
            MeshMaterial3d(bright_steel.clone()),
            Transform::from_xyz(i as f32 * 0.26, -0.51, 0.118)
                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            ChildOf(dozer_blade),
        ));
    }
    let cheek_mesh = meshes.add(Cuboid::new(0.08, 1.12, 0.42));
    let skid_mesh = meshes.add(Cuboid::new(0.14, 0.20, 0.28));
    let rib_mesh = meshes.add(Cuboid::new(0.09, 1.06, 0.17));
    let pole_mesh = meshes.add(Cylinder::new(0.018, 0.42));
    let tip_mesh = meshes.add(Cylinder::new(0.034, 0.15));
    for s in [-1.0_f32, 1.0_f32] {
        spawn_inked_part(
            &mut commands,
            dozer_blade,
            if s < 0.0 {
                "bulldozer/blade_cheek_l"
            } else {
                "bulldozer/blade_cheek_r"
            },
            cheek_mesh.clone(),
            dozer_yellow.clone(),
            ink.clone(),
            Transform::from_xyz(s * 2.00, -0.02, 0.10),
        );
        commands.spawn((
            Mesh3d(skid_mesh.clone()),
            MeshMaterial3d(dark_steel.clone()),
            Transform::from_xyz(s * 1.98, -0.49, 0.18),
            ChildOf(dozer_blade),
        ));
        for rx in [0.42_f32, 1.12_f32, 1.71_f32] {
            commands.spawn((
                Mesh3d(rib_mesh.clone()),
                MeshMaterial3d(dozer_rim.clone()),
                Transform::from_xyz(rx * s, 0.04, -0.14),
                ChildOf(dozer_blade),
            ));
        }
        // High-visibility blade corner marker flags
        commands.spawn((
            Mesh3d(pole_mesh.clone()),
            MeshMaterial3d(dark_steel.clone()),
            Transform::from_xyz(1.96 * s, 0.85, 0.0),
            ChildOf(dozer_blade),
        ));
        commands.spawn((
            Mesh3d(tip_mesh.clone()),
            MeshMaterial3d(signal_red.clone()),
            Transform::from_xyz(1.96 * s, 1.05, 0.0),
            ChildOf(dozer_blade),
        ));
    }

    // --- 20t Multi-Joint Flatbed Truck ---
    let truck_chassis = commands
        .spawn((
            Name::new("truck/chassis"),
            TruckChassisRoot,
            Transform::default(),
            Visibility::Hidden,
        ))
        .id();
    spawn_inked_part(
        &mut commands,
        truck_chassis,
        "truck/frame",
        meshes.add(Cuboid::new(2.20, 0.42, 6.20)),
        dark_steel.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.0, 0.0),
    );
    spawn_inked_part(
        &mut commands,
        truck_chassis,
        "truck/cab",
        meshes.add(Cuboid::new(2.34, 1.65, 1.85)),
        truck_cream.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 1.02, 2.28),
    );
    spawn_inked_part(
        &mut commands,
        truck_chassis,
        "truck/cab_stripe",
        meshes.add(Cuboid::new(2.38, 0.34, 1.88)),
        truck_blue.clone(),
        ink.clone(),
        Transform::from_xyz(0.0, 0.62, 2.28),
    );
    spawn_inked_part(
        &mut commands,
        truck_chassis,
        "truck/windshield",
        meshes.add(Cuboid::new(2.12, 0.66, 0.08)),
        cab_glass,
        ink.clone(),
        Transform::from_xyz(0.0, 1.28, 3.21),
    );

    let truck_deck = commands
        .spawn((
            Name::new("truck/deck"),
            TruckDeckRoot,
            Transform::default(),
            Visibility::Hidden,
        ))
        .id();
    spawn_inked_part(
        &mut commands,
        truck_deck,
        "truck/flatbed",
        meshes.add(Cuboid::new(2.50, 0.24, 4.40)),
        truck_cream,
        ink.clone(),
        Transform::from_xyz(0.0, 0.0, 0.0),
    );
    spawn_inked_part(
        &mut commands,
        truck_deck,
        "truck/deck_trim_l",
        meshes.add(Cuboid::new(0.10, 0.34, 4.42)),
        truck_blue.clone(),
        ink.clone(),
        Transform::from_xyz(-1.26, 0.08, 0.0),
    );
    spawn_inked_part(
        &mut commands,
        truck_deck,
        "truck/deck_trim_r",
        meshes.add(Cuboid::new(0.10, 0.34, 4.42)),
        truck_blue,
        ink.clone(),
        Transform::from_xyz(1.26, 0.08, 0.0),
    );

    let wheel_mesh = meshes.add(Cylinder::new(0.52, 0.36));
    let wheel_rot = Transform::from_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2));
    for idx in 0..4 {
        let wheel = commands
            .spawn((
                Name::new(format!("truck/wheel_{idx}")),
                TruckWheelRoot(idx),
                Transform::default(),
                Visibility::Hidden,
            ))
            .id();
        spawn_inked_part(
            &mut commands,
            wheel,
            "truck/tire",
            wheel_mesh.clone(),
            dark_steel.clone(),
            ink.clone(),
            wheel_rot,
        );
    }

    // --- Shared Cargo Handles ---
    commands.insert_resource(VehicleAndCargoHandles {
        cargo_mesh: meshes.add(Cuboid::new(1.0, 1.0, 1.0)),
        cargo_standard: materials.add(make_uri_material(
            CargoVisualKind::Standard.color(),
            0.62,
            0.0,
            0.25,
            0.06,
            layout,
        )),
        cargo_blue: materials.add(make_uri_material(
            CargoVisualKind::Blue.color(),
            0.58,
            0.0,
            0.28,
            0.06,
            layout,
        )),
        cargo_red: materials.add(make_uri_material(
            CargoVisualKind::Red.color(),
            0.58,
            0.0,
            0.28,
            0.06,
            layout,
        )),
        ink,
        cargo_entities: HashMap::new(),
    });
}

fn build_curved_blade_mesh(width: f32, height: f32, curve_depth: f32, segments: usize) -> Mesh {
    let hw = width * 0.5;
    let half_t = 0.045_f32;
    let segs = segments.max(2);
    let mut positions = Vec::with_capacity((segs + 1) * 4);
    let mut indices = Vec::with_capacity(segs * 12 + 12);

    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let y = -height * 0.5 + t * height;
        // Concave forward-scooping moldboard (+Z forward): belly recesses toward -Z.
        let z_curve = -curve_depth * (1.0 - (2.0 * t - 1.0).powi(2));
        // Front face vertices (left, right)
        positions.push([-hw, y, z_curve + half_t]);
        positions.push([hw, y, z_curve + half_t]);
        // Back face vertices (left, right)
        positions.push([-hw, y, z_curve - half_t]);
        positions.push([hw, y, z_curve - half_t]);
    }

    for i in 0..segs {
        let b = (i * 4) as u32;
        let n = b + 4;
        // Front (+Z)
        indices.extend_from_slice(&[b, b + 1, n + 1, b, n + 1, n]);
        // Back (-Z)
        indices.extend_from_slice(&[b + 2, n + 3, b + 3, b + 2, n + 2, n + 3]);
        // Left side (-X)
        indices.extend_from_slice(&[b + 2, b, n, b + 2, n, n + 2]);
        // Right side (+X)
        indices.extend_from_slice(&[b + 1, b + 3, n + 3, b + 1, n + 3, n + 1]);
    }
    // Bottom & top caps
    let last = (segs * 4) as u32;
    indices.extend_from_slice(&[0, 2, 3, 0, 3, 1]);
    indices.extend_from_slice(&[last, last + 1, last + 3, last, last + 3, last + 2]);

    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_indices(Indices::U32(indices));
    // Bevy 0.20 compute_flat_normals() panics on indexed meshes; unindex first.
    mesh.duplicate_vertices();
    mesh.compute_flat_normals();
    mesh
}

fn apply_terrain_chunk_updates(
    mut commands: Commands,
    mut grid: ResMut<TerrainVisualGrid>,
    mut handles: ResMut<TerrainChunkHandles>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    if !grid.enabled || grid.pending_len() == 0 {
        return;
    }
    let Some(material) = handles.material.clone() else {
        return;
    };
    let srgb = grid.srgb_vertex_colors;
    let updates = grid.drain_pending();
    grid.last_uploaded_chunks.clear();

    for update in updates {
        if let Err(err) = update.validate() {
            warn!("Rejected invalid TerrainChunkUpdate: {err}");
            grid.rejected_chunk_count += 1;
            continue;
        }
        let key = (update.chunk_x, update.chunk_z);
        if let Some((_, mesh_handle)) = handles.chunks.get(&key)
            && let Some(mut mesh) = meshes.get_mut(mesh_handle)
        {
            update.apply_to_mesh(&mut mesh, srgb);
        } else {
            let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
            update.apply_to_mesh(&mut mesh, srgb);
            let mesh_handle = meshes.add(mesh);
            let entity = commands
                .spawn((
                    Name::new(format!("terrain_chunk/{}_{}", update.chunk_x, update.chunk_z)),
                    TerrainChunkEntity {
                        chunk_x: update.chunk_x,
                        chunk_z: update.chunk_z,
                    },
                    Mesh3d(mesh_handle.clone()),
                    MeshMaterial3d(material.clone()),
                    Transform::IDENTITY,
                ))
                .id();
            handles.chunks.insert(key, (entity, mesh_handle));
        }
        grid.uploaded_chunk_count += 1;
        grid.last_uploaded_chunks.push(key);
    }
}

fn sync_pose_entity(
    pose: Option<Pose3dYup>,
    transform: &mut Mut<Transform>,
    visibility: &mut Mut<Visibility>,
) {
    if let Some(tf) = pose.and_then(Pose3dYup::to_transform) {
        transform.set_if_neq(tf);
        visibility.set_if_neq(Visibility::Visible);
    } else {
        visibility.set_if_neq(Visibility::Hidden);
    }
}

fn lug_local_transform(side: i8, slot: usize, travel_m: f32) -> Transform {
    let x = if side < 0 { -1.08_f32 } else { 1.08_f32 };
    let l = TRACK_STRAIGHT_LEN_M;
    let r = TRACK_ARC_RADIUS_M;
    let pi_r = std::f32::consts::PI * r;
    let u = ((slot as f32 / TRACK_LUG_COUNT_PER_SIDE as f32) * TRACK_LOOP_LEN_M + travel_m)
        .rem_euclid(TRACK_LOOP_LEN_M);
    // Smooth oval track path wrapping front idler & rear drive sprocket (bottom flush at y = -0.942 m).
    let (z, y, angle) = if u < l {
        // Bottom ground-contact run (cleat faces downward -Y -> flip PI)
        (u - l * 0.5, -r, std::f32::consts::PI)
    } else if u < l + pi_r {
        // Front sprocket arc (+Z)
        let a = (u - l) / r;
        (l * 0.5 + r * a.sin(), -r * a.cos(), std::f32::consts::PI - a)
    } else if u < 2.0 * l + pi_r {
        // Top forward run (cleat faces upward +Y -> 0)
        (l * 1.5 + pi_r - u, r, 0.0)
    } else {
        // Rear drive sprocket arc (-Z)
        let a = std::f32::consts::PI + (u - 2.0 * l - pi_r) / r;
        (-l * 0.5 + r * a.sin(), -r * a.cos(), -a)
    };
    Transform::from_xyz(x, y - 0.508, z).with_rotation(Quat::from_rotation_x(angle))
}

fn segment_cylinder_transform(a: Vec3, b: Vec3) -> Option<Transform> {
    let diff = b - a;
    let len = diff.length();
    if !len.is_finite() || len < 1e-4 {
        return None;
    }
    let dir = diff / len;
    Some(Transform {
        translation: (a + b) * 0.5,
        rotation: Quat::from_rotation_arc(Vec3::Y, dir),
        scale: Vec3::new(1.0, len, 1.0),
    })
}

#[allow(clippy::type_complexity)]
fn sync_vehicle_visuals(
    frame: Res<VehicleVisualFrame>,
    mut dozer_chassis: Query<
        (&mut Transform, &mut Visibility),
        (
            With<BulldozerChassisRoot>,
            Without<BulldozerLiftArmRoot>,
            Without<BulldozerBladeRoot>,
            Without<BulldozerTrackLug>,
            Without<BulldozerCylinderBarrel>,
            Without<BulldozerCylinderRod>,
            Without<TruckChassisRoot>,
            Without<TruckDeckRoot>,
            Without<TruckWheelRoot>,
        ),
    >,
    mut dozer_arm: Query<
        (&mut Transform, &mut Visibility),
        (
            With<BulldozerLiftArmRoot>,
            Without<BulldozerBladeRoot>,
            Without<BulldozerTrackLug>,
            Without<BulldozerCylinderBarrel>,
            Without<BulldozerCylinderRod>,
            Without<TruckChassisRoot>,
            Without<TruckDeckRoot>,
            Without<TruckWheelRoot>,
        ),
    >,
    mut dozer_blade: Query<
        (&mut Transform, &mut Visibility),
        (
            With<BulldozerBladeRoot>,
            Without<BulldozerTrackLug>,
            Without<BulldozerCylinderBarrel>,
            Without<BulldozerCylinderRod>,
            Without<TruckChassisRoot>,
            Without<TruckDeckRoot>,
            Without<TruckWheelRoot>,
        ),
    >,
    mut lugs: Query<
        (&BulldozerTrackLug, &mut Transform),
        (
            Without<BulldozerCylinderBarrel>,
            Without<BulldozerCylinderRod>,
            Without<TruckChassisRoot>,
            Without<TruckDeckRoot>,
            Without<TruckWheelRoot>,
        ),
    >,
    mut cyl_barrels: Query<
        (&BulldozerCylinderBarrel, &mut Transform, &mut Visibility),
        (
            Without<BulldozerCylinderRod>,
            Without<TruckChassisRoot>,
            Without<TruckDeckRoot>,
            Without<TruckWheelRoot>,
        ),
    >,
    mut cyl_rods: Query<
        (&BulldozerCylinderRod, &mut Transform, &mut Visibility),
        (
            Without<TruckChassisRoot>,
            Without<TruckDeckRoot>,
            Without<TruckWheelRoot>,
        ),
    >,
    mut truck_chassis: Query<
        (&mut Transform, &mut Visibility),
        (
            With<TruckChassisRoot>,
            Without<TruckDeckRoot>,
            Without<TruckWheelRoot>,
        ),
    >,
    mut truck_deck: Query<(&mut Transform, &mut Visibility), (With<TruckDeckRoot>, Without<TruckWheelRoot>)>,
    mut truck_wheels: Query<(&TruckWheelRoot, &mut Transform, &mut Visibility)>,
) {
    if !frame.is_changed() {
        return;
    }
    let dozer = frame.bulldozer;
    for (mut tf, mut vis) in &mut dozer_chassis {
        sync_pose_entity(dozer.map(|d| d.chassis), &mut tf, &mut vis);
    }
    for (mut tf, mut vis) in &mut dozer_arm {
        sync_pose_entity(dozer.map(|d| d.lift_arm), &mut tf, &mut vis);
    }
    for (mut tf, mut vis) in &mut dozer_blade {
        sync_pose_entity(dozer.map(|d| d.blade), &mut tf, &mut vis);
    }
    if let Some(d) = dozer {
        for (lug, mut tf) in &mut lugs {
            let travel = if lug.side < 0 {
                d.left_track_travel_m
            } else {
                d.right_track_travel_m
            };
            if travel.is_finite() {
                tf.set_if_neq(lug_local_transform(lug.side, lug.slot, travel));
            }
        }
    }
    let chassis_tf = dozer.and_then(|d| d.chassis.to_transform());
    let blade_tf = dozer.and_then(|d| d.blade.to_transform());
    for (barrel, mut tf, mut vis) in &mut cyl_barrels {
        let seg = chassis_tf.zip(blade_tf).and_then(|(ct, bt)| {
            let s = barrel.side as f32;
            let from = ct.transform_point(Vec3::new(0.94 * s, 1.02, 1.43));
            let to = bt.transform_point(Vec3::new(1.12 * s, 0.0, -0.18));
            segment_cylinder_transform(from, from.lerp(to, 0.58))
        });
        if let Some(next_tf) = seg {
            tf.set_if_neq(next_tf);
            vis.set_if_neq(Visibility::Visible);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
    for (rod, mut tf, mut vis) in &mut cyl_rods {
        let seg = chassis_tf.zip(blade_tf).and_then(|(ct, bt)| {
            let s = rod.side as f32;
            let from = ct.transform_point(Vec3::new(0.94 * s, 1.02, 1.43));
            let to = bt.transform_point(Vec3::new(1.12 * s, 0.0, -0.18));
            segment_cylinder_transform(from, to)
        });
        if let Some(next_tf) = seg {
            tf.set_if_neq(next_tf);
            vis.set_if_neq(Visibility::Visible);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }

    let truck = frame.truck;
    for (mut tf, mut vis) in &mut truck_chassis {
        sync_pose_entity(truck.map(|t| t.chassis), &mut tf, &mut vis);
    }
    for (mut tf, mut vis) in &mut truck_deck {
        sync_pose_entity(truck.map(|t| t.deck), &mut tf, &mut vis);
    }
    for (wheel, mut tf, mut vis) in &mut truck_wheels {
        let pose = truck.and_then(|t| t.wheels.get(wheel.0).copied());
        sync_pose_entity(pose, &mut tf, &mut vis);
    }
}

fn sync_cargo_visuals(
    mut commands: Commands,
    frame: Res<CargoVisualFrame>,
    handles: Option<ResMut<VehicleAndCargoHandles>>,
    mut cargo_query: Query<(&CargoBoxRoot, &mut Transform)>,
) {
    if !frame.is_changed() {
        return;
    }
    let Some(mut handles) = handles else {
        return;
    };

    let mut alive = HashSet::with_capacity(frame.items.len());
    let mut targets: HashMap<u64, Transform> = HashMap::with_capacity(frame.items.len());

    for item in &frame.items {
        let Some(mut tf) = item.pose.to_transform() else {
            continue;
        };
        if !item.half_extents_m.iter().all(|v| v.is_finite() && *v > 0.0) {
            continue;
        }
        tf.scale = Vec3::new(
            item.half_extents_m[0] * 2.0,
            item.half_extents_m[1] * 2.0,
            item.half_extents_m[2] * 2.0,
        );
        alive.insert(item.id);
        targets.insert(item.id, tf);

        let needs_respawn = matches!(
            handles.cargo_entities.get(&item.id),
            Some((_, prev_kind)) if *prev_kind != item.kind
        );
        if needs_respawn && let Some((old_entity, _)) = handles.cargo_entities.remove(&item.id) {
            commands.entity(old_entity).despawn();
        }

        if !handles.cargo_entities.contains_key(&item.id) {
            let root = commands
                .spawn((
                    Name::new(format!("cargo/{}", item.id)),
                    CargoBoxRoot(item.id),
                    tf,
                    Visibility::Visible,
                ))
                .id();
            spawn_inked_part(
                &mut commands,
                root,
                "cargo/box",
                handles.cargo_mesh.clone(),
                handles.cargo_material(item.kind).clone(),
                handles.ink.clone(),
                Transform::IDENTITY,
            );
            handles.cargo_entities.insert(item.id, (root, item.kind));
        }
    }

    for (root, mut tf) in &mut cargo_query {
        if let Some(target) = targets.get(&root.0) {
            tf.set_if_neq(*target);
        }
    }

    let stale: Vec<u64> = handles
        .cargo_entities
        .keys()
        .copied()
        .filter(|id| !alive.contains(id))
        .collect();
    for id in stale {
        if let Some((entity, _)) = handles.cargo_entities.remove(&id) {
            commands.entity(entity).despawn();
        }
    }
}

fn draw_grain_fallback_gizmos(state: Res<GrainVisualState>, mut gizmos: Gizmos) {
    if state.using_gpu_buffer || state.cpu_instances.is_empty() {
        return;
    }
    let limit = state.max_fallback_instances.min(state.cpu_instances.len());
    for inst in &state.cpu_instances[..limit] {
        let [x, y, z, r] = inst.pos_radius;
        let [cr, cg, cb, _] = inst.color_mat;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() || !r.is_finite() || r <= 0.0 {
            continue;
        }
        gizmos.sphere(
            Isometry3d::from_translation(Vec3::new(x, y, z)),
            r,
            Color::srgb(cr.clamp(0.0, 1.0), cg.clamp(0.0, 1.0), cb.clamp(0.0, 1.0)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_chunk(cx: usize, cz: usize, height: f32) -> TerrainChunkUpdate {
        let mut positions = Vec::with_capacity(TERRAIN_CHUNK_VERTEX_COUNT);
        let mut normals = Vec::with_capacity(TERRAIN_CHUNK_VERTEX_COUNT);
        let mut vertex_colors = Vec::with_capacity(TERRAIN_CHUNK_VERTEX_COUNT);
        for lz in 0..TERRAIN_CHUNK_VERTS_PER_SIDE {
            for lx in 0..TERRAIN_CHUNK_VERTS_PER_SIDE {
                positions.push([lx as f32 * 0.125, height, lz as f32 * 0.125]);
                normals.push([0.0, 1.0, 0.0]);
                vertex_colors.push([0.65, 0.44, 0.27, 1.0]);
            }
        }
        let mut indices = Vec::with_capacity(32 * 32 * 6);
        for lz in 0..32u32 {
            for lx in 0..32u32 {
                let i00 = lz * 33 + lx;
                let i10 = i00 + 1;
                let i01 = i00 + 33;
                let i11 = i01 + 1;
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }
        TerrainChunkUpdate {
            chunk_x: cx,
            chunk_z: cz,
            positions,
            normals,
            vertex_colors,
            indices,
        }
    }

    #[test]
    fn dirty_chunk_upload_reuses_entity_and_mesh_in_place() {
        let mut world = World::new();
        let mut materials = Assets::<StandardMaterial>::default();
        let terrain_mat = materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.94,
            metallic: 0.0,
            reflectance: 0.05,
            cull_mode: Some(Face::Back),
            ..default()
        });
        world.insert_resource(Assets::<Mesh>::default());
        world.insert_resource(TerrainChunkHandles {
            material: Some(terrain_mat),
            chunks: HashMap::new(),
        });
        let mut grid = TerrainVisualGrid::default();
        grid.push_chunk_update(sample_chunk(2, 3, 0.0));
        world.insert_resource(grid);

        let sys = world.register_system(apply_terrain_chunk_updates);
        world.run_system(sys).unwrap();
        let (first_entity, first_mesh) = world
            .resource::<TerrainChunkHandles>()
            .chunks
            .get(&(2, 3))
            .unwrap()
            .clone();
        assert_eq!(world.resource::<TerrainVisualGrid>().uploaded_chunk_count, 1);

        // Push updated heights for the same chunk; entity & Mesh handle must stay identical.
        world
            .resource_mut::<TerrainVisualGrid>()
            .push_chunk_update(sample_chunk(2, 3, 0.75));
        world.run_system(sys).unwrap();
        let (second_entity, second_mesh) = world
            .resource::<TerrainChunkHandles>()
            .chunks
            .get(&(2, 3))
            .unwrap()
            .clone();
        assert_eq!(first_entity, second_entity);
        assert_eq!(first_mesh, second_mesh);
        assert_eq!(world.resource::<TerrainVisualGrid>().uploaded_chunk_count, 2);
        let mesh = world.resource::<Assets<Mesh>>().get(&second_mesh).unwrap();
        let pos = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        assert!((pos[0][1] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn bulldozer_truck_and_cargo_sync_read_only_without_gpu() {
        let mut world = World::new();
        let mut meshes = Assets::<Mesh>::default();
        let mut materials = Assets::<StationMaterial>::default();
        let mut inks = Assets::<InkMaterial>::default();
        let layout = neutral_station_layout();
        let mat = materials.add(make_uri_material(Color::WHITE, 0.5, 0.0, 0.3, 0.0, &layout));
        world.insert_resource(VehicleAndCargoHandles {
            cargo_mesh: meshes.add(Cuboid::new(1.0, 1.0, 1.0)),
            cargo_standard: mat.clone(),
            cargo_blue: mat.clone(),
            cargo_red: mat,
            ink: inks.add(InkMaterial::default()),
            cargo_entities: HashMap::new(),
        });
        world.insert_resource(meshes);
        world.insert_resource(VehicleVisualFrame {
            bulldozer: Some(BulldozerVisualPose {
                chassis: Pose3dYup {
                    translation: [3.0, 0.6, -2.0],
                    rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                lift_arm: Pose3dYup {
                    translation: [3.0, 0.7, -1.0],
                    rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                blade: Pose3dYup {
                    translation: [3.0, 0.5, 0.5],
                    rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                left_track_travel_m: 1.5,
                right_track_travel_m: 0.7,
            }),
            truck: Some(TruckVisualPose {
                chassis: Pose3dYup {
                    translation: [-4.0, 1.0, 2.0],
                    rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                deck: Pose3dYup {
                    translation: [-4.0, 1.5, 0.8],
                    rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                wheels: [Pose3dYup::default(); 4],
            }),
        });
        world.insert_resource(CargoVisualFrame {
            items: vec![CargoVisualEntry {
                id: 7,
                kind: CargoVisualKind::Blue,
                half_extents_m: CargoVisualKind::Blue.default_half_extents_m(),
                pose: Pose3dYup {
                    translation: [1.0, 0.2, -0.5],
                    rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
            }],
        });

        let dozer = world
            .spawn((BulldozerChassisRoot, Transform::default(), Visibility::Hidden))
            .id();
        let blade = world
            .spawn((BulldozerBladeRoot, Transform::default(), Visibility::Hidden))
            .id();
        let lug = world
            .spawn((
                BulldozerTrackLug { side: -1, slot: 0 },
                Transform::default(),
            ))
            .id();
        let truck = world
            .spawn((TruckChassisRoot, Transform::default(), Visibility::Hidden))
            .id();

        let sys_v = world.register_system(sync_vehicle_visuals);
        let sys_c = world.register_system(sync_cargo_visuals);
        world.run_system(sys_v).unwrap();
        world.run_system(sys_c).unwrap();

        assert_eq!(world.get::<Transform>(dozer).unwrap().translation, Vec3::new(3.0, 0.6, -2.0));
        assert_eq!(world.get::<Visibility>(dozer).unwrap(), &Visibility::Visible);
        assert_eq!(world.get::<Transform>(blade).unwrap().translation, Vec3::new(3.0, 0.5, 0.5));
        assert_eq!(world.get::<Transform>(truck).unwrap().translation, Vec3::new(-4.0, 1.0, 2.0));
        assert_ne!(world.get::<Transform>(lug).unwrap().translation, Vec3::ZERO);

        let cargo_entity = world.resource::<VehicleAndCargoHandles>().cargo_entities[&7].0;
        let cargo_tf = world.get::<Transform>(cargo_entity).unwrap();
        assert_eq!(cargo_tf.translation, Vec3::new(1.0, 0.2, -0.5));
        assert!((cargo_tf.scale - Vec3::new(0.10, 0.08, 0.10)).length() < 1e-6);

        // Removing cargo id despawns it cleanly.
        world.resource_mut::<CargoVisualFrame>().items.clear();
        world.run_system(sys_c).unwrap();
        assert!(world.resource::<VehicleAndCargoHandles>().cargo_entities.is_empty());
        assert!(world.get_entity(cargo_entity).is_err());
    }

    #[test]
    fn curved_blade_mesh_builds_flat_normals_without_panic() {
        let blade = build_curved_blade_mesh(4.08, 1.18, 0.34, 8);
        assert!(blade.indices().is_none(), "duplicate_vertices() must unindex before flat normals");
        let positions = blade
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let normals = blade
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .unwrap()
            .as_float3()
            .unwrap();
        assert_eq!(positions.len(), normals.len());
        assert!(!positions.is_empty());
        assert!(normals.iter().flatten().all(|v| v.is_finite()));
        // Middle of moldboard must recess behind top/bottom lips (concave forward scoop).
        let mid_z = positions
            .iter()
            .filter(|p| p[1].abs() < 0.05)
            .map(|p| p[2])
            .fold(f32::INFINITY, f32::min);
        assert!(mid_z < -0.25, "expected concave recess < -0.25, got {mid_z}");
    }
}
