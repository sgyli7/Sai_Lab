//! Read-only URI-styled Bevy 0.20.1 visual plugin for Goose V0.3R3.
//!
//! Parses the frozen `bundle/sailab/light/robot.xml` and referenced OBJ meshes
//! without owning any physics, kinematics, or policy state. Body roots consume
//! completed world poses from [`GooseVisualFrame`] in Bevy's right-handed Y-up
//! frame (`P([x, y, z]) = [x, z, -y]`, `det = +1` preserving CCW winding).

use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use bevy::{
    asset::RenderAssetUsages,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    transform::TransformSystems,
};
use robot_minigame::{
    basis::{engine_to_source_rotation, source_to_engine_rotation, source_to_engine_vector},
    goose::yaw_from_source_quat_wxyz,
};
use sha2::{Digest, Sha256};

use crate::{
    StationScene,
    geometry::StationLayout,
    material::{InkMaterial, StationEnamel, StationMaterial},
};

/// Canonical 21 Goose V0.3R3 body names in `robot.xml` DFS order.
pub const GOOSE_BODY_COUNT: usize = 21;
pub const GOOSE_BODY_NAMES: [&str; GOOSE_BODY_COUNT] = [
    "torso",
    "neck_yaw",
    "neck_pitch",
    "neck_mid_pitch",
    "head_pitch",
    "head_roll",
    "beak_hinge",
    "beak_input_rotor",
    "beak_coupler_link",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
];

/// Relative path from the frozen handoff bundle root to the light variant `robot.xml`.
pub const GOOSE_LIGHT_ROBOT_XML_REL: &str = "sailab/light/robot.xml";

/// Material role assigned to each Goose visual mesh part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GoosePartRole {
    /// Theme-swappable outer shell (torso, neck base/mid, head, hip exteriors).
    Shell,
    /// Dark anodized/printed mechanical housings and bearing covers.
    DarkMechanics,
    /// Tangerine beak and shoe shells.
    TangerineAccent,
    /// Golden amber flat rounded soles.
    SoleAmber,
    /// Matte rubber beak grip cassette pads.
    GripRubber,
}

/// Official Goose V0.3R3 CMF palettes from `bundle/appearance/showcase_receipt.json`.
#[derive(Resource, Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum GoosePalette {
    /// Warm Cream `#F2E5CF` (default).
    #[default]
    Cream,
    /// Sky `#6BC4E8`.
    Sky,
    /// Graphite `#454952`.
    Graphite,
    /// Lavender `#B69CE2`.
    Lavender,
}

impl GoosePalette {
    pub const ALL: [Self; 4] = [Self::Cream, Self::Sky, Self::Graphite, Self::Lavender];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cream => "cream",
            Self::Sky => "sky",
            Self::Graphite => "graphite",
            Self::Lavender => "lavender",
        }
    }

    #[must_use]
    pub const fn shell_hex(self) -> &'static str {
        match self {
            Self::Cream => "#F2E5CF",
            Self::Sky => "#6BC4E8",
            Self::Graphite => "#454952",
            Self::Lavender => "#B69CE2",
        }
    }

    #[must_use]
    pub const fn shell_srgb(self) -> [f32; 3] {
        match self {
            Self::Cream => [0xF2 as f32 / 255.0, 0xE5 as f32 / 255.0, 0xCF as f32 / 255.0],
            Self::Sky => [0x6B as f32 / 255.0, 0xC4 as f32 / 255.0, 0xE8 as f32 / 255.0],
            Self::Graphite => [0x45 as f32 / 255.0, 0x49 as f32 / 255.0, 0x52 as f32 / 255.0],
            Self::Lavender => [0xB6 as f32 / 255.0, 0x9C as f32 / 255.0, 0xE2 as f32 / 255.0],
        }
    }

    #[must_use]
    pub fn shell_color(self) -> Color {
        let [r, g, b] = self.shell_srgb();
        Color::srgb(r, g, b)
    }

    #[must_use]
    pub fn color_for_role(self, role: GoosePartRole) -> Color {
        match role {
            GoosePartRole::Shell => self.shell_color(),
            GoosePartRole::DarkMechanics => Color::srgb(0.106, 0.122, 0.141),
            GoosePartRole::TangerineAccent => Color::srgb(1.000, 0.416, 0.075),
            GoosePartRole::SoleAmber => Color::srgb(1.000, 0.765, 0.169),
            GoosePartRole::GripRubber => Color::srgb(0.078, 0.094, 0.114),
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Cream => Self::Sky,
            Self::Sky => Self::Graphite,
            Self::Graphite => Self::Lavender,
            Self::Lavender => Self::Cream,
        }
    }
}

/// Parsed visual mesh buffer in Bevy Y-up coordinates, local to its owning body frame.
#[derive(Debug, Clone)]
pub struct GooseVisualMesh {
    pub geom_name: String,
    pub mesh_name: String,
    pub body_name: String,
    pub role: GoosePartRole,
    pub source_group: u32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub local_translation_yup: [f32; 3],
    pub local_rotation_xyzw_yup: [f32; 4],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
}

impl GooseVisualMesh {
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    #[must_use]
    pub fn to_bevy_mesh(&self) -> Mesh {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions.clone());
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals.clone());
        mesh.insert_indices(Indices::U32(self.indices.clone()));
        mesh
    }
}

/// One Goose body node parsed from `robot.xml`, with rest-pose world transform (for initial display).
#[derive(Debug, Clone)]
pub struct GooseBodySpec {
    pub name: String,
    pub rest_translation_yup: [f32; 3],
    pub rest_rotation_xyzw_yup: [f32; 4],
    pub meshes: Vec<GooseVisualMesh>,
}

/// Immutable parsed visual model loaded from the frozen Goose bundle.
#[derive(Resource, Debug, Clone)]
pub struct GooseVisualModel {
    inner: Arc<GooseVisualModelData>,
}

#[derive(Debug)]
struct GooseVisualModelData {
    xml_path: PathBuf,
    xml_sha256: String,
    bodies: Vec<GooseBodySpec>,
    body_index: HashMap<String, usize>,
    total_vertices: usize,
    total_triangles: usize,
}

impl GooseVisualModel {
    /// Resolve the repository's default frozen Goose bundle root (`artifacts/goose_v03r3_280_handoff_20261130/bundle`).
    #[must_use]
    pub fn default_bundle_root() -> PathBuf {
        if let Some(path) = std::env::var_os("BEVY_SIM2SIM_GOOSE_BUNDLE") {
            return PathBuf::from(path);
        }
        let relative = Path::new("artifacts/goose_v03r3_280_handoff_20261130/bundle");
        if relative.is_dir() {
            relative.to_path_buf()
        } else {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../..")
                .join(relative)
        }
    }

    /// Load Goose visual meshes from a frozen bundle root (`<bundle>/sailab/light/robot.xml`).
    pub fn load_from_bundle_root(bundle_root: &Path) -> Result<Self, String> {
        Self::load_from_robot_xml(&bundle_root.join(GOOSE_LIGHT_ROBOT_XML_REL))
    }

    /// Parse `robot.xml` and load all selected visual OBJ meshes into memory (read-only).
    ///
    /// Bodies that define `group="2"` (`vis_*`) meshes use those meshes exclusively;
    /// bodies without `group="2"` meshes fall back to their exterior `group="3"` shell meshes
    /// (excluding thin internal `*_pair_*` guard strips) so the full articulated Goose renders.
    pub fn load_from_robot_xml(xml_path: &Path) -> Result<Self, String> {
        let xml_bytes = fs::read(xml_path)
            .map_err(|e| format!("failed to read {}: {e}", xml_path.display()))?;
        let xml_sha256 = format!("{:x}", Sha256::digest(&xml_bytes));
        let xml_text = String::from_utf8(xml_bytes)
            .map_err(|e| format!("invalid UTF-8 in {}: {e}", xml_path.display()))?;
        let xml_dir = xml_path
            .parent()
            .ok_or_else(|| format!("robot.xml has no parent dir: {}", xml_path.display()))?;

        let (mesh_assets, parsed_bodies) = parse_robot_xml(&xml_text)?;
        if parsed_bodies.is_empty() {
            return Err("robot.xml contained no body nodes".into());
        }

        let mut bodies = Vec::with_capacity(parsed_bodies.len());
        let mut body_index = HashMap::with_capacity(parsed_bodies.len());
        let mut obj_cache: HashMap<String, RawObjMesh> = HashMap::new();
        let mut total_vertices = 0usize;
        let mut total_triangles = 0usize;

        for (idx, body) in parsed_bodies.into_iter().enumerate() {
            let has_group2_vis = body
                .geoms
                .iter()
                .any(|g| g.group == Some(2) && g.geom_type.as_deref() == Some("mesh"));
            let mut body_meshes = Vec::new();
            for geom in body.geoms {
                if geom.geom_type.as_deref() != Some("mesh") {
                    continue;
                }
                let Some(mesh_name) = geom.mesh.as_deref() else {
                    continue;
                };
                let group = geom.group.unwrap_or(0);
                let include = if has_group2_vis {
                    group == 2
                } else {
                    group == 3 && !geom.name.contains("_pair_")
                };
                if !include {
                    continue;
                }
                let asset = mesh_assets
                    .get(mesh_name)
                    .ok_or_else(|| format!("missing <mesh name=\"{mesh_name}\"> asset"))?;
                let raw = if let Some(cached) = obj_cache.get(mesh_name) {
                    cached
                } else {
                    let obj_path = xml_dir.join(&asset.file);
                    let parsed = load_obj_yup(&obj_path, asset.scale)?;
                    obj_cache.entry(mesh_name.to_owned()).or_insert(parsed)
                };
                let role = classify_part_role(&geom.name, mesh_name);
                let local_t = source_to_engine_vector(geom.pos);
                let local_q = source_to_engine_rotation(geom.quat_wxyz)
                    .map_err(|e| format!("invalid geom quat on '{}': {e}", geom.name))?;
                total_vertices += raw.positions.len();
                total_triangles += raw.indices.len() / 3;
                body_meshes.push(GooseVisualMesh {
                    geom_name: geom.name,
                    mesh_name: mesh_name.to_owned(),
                    body_name: body.name.clone(),
                    role,
                    source_group: group,
                    positions: raw.positions.clone(),
                    normals: raw.normals.clone(),
                    indices: raw.indices.clone(),
                    local_translation_yup: local_t,
                    local_rotation_xyzw_yup: local_q,
                    aabb_min: raw.aabb_min,
                    aabb_max: raw.aabb_max,
                });
            }
            if body_index.insert(body.name.clone(), idx).is_some() {
                return Err(format!("duplicate body name '{}' in robot.xml", body.name));
            }
            bodies.push(GooseBodySpec {
                name: body.name,
                rest_translation_yup: body.rest_translation_yup,
                rest_rotation_xyzw_yup: body.rest_rotation_xyzw_yup,
                meshes: body_meshes,
            });
        }

        if bodies.len() != GOOSE_BODY_COUNT {
            return Err(format!(
                "expected {GOOSE_BODY_COUNT} Goose bodies in robot.xml, found {}",
                bodies.len()
            ));
        }

        Ok(Self {
            inner: Arc::new(GooseVisualModelData {
                xml_path: xml_path.to_path_buf(),
                xml_sha256,
                bodies,
                body_index,
                total_vertices,
                total_triangles,
            }),
        })
    }

    #[must_use]
    pub fn xml_path(&self) -> &Path {
        &self.inner.xml_path
    }

    #[must_use]
    pub fn xml_sha256(&self) -> &str {
        &self.inner.xml_sha256
    }

    #[must_use]
    pub fn bodies(&self) -> &[GooseBodySpec] {
        &self.inner.bodies
    }

    #[must_use]
    pub fn body_index(&self, name: &str) -> Option<usize> {
        self.inner.body_index.get(name).copied()
    }

    #[must_use]
    pub fn mesh_count(&self) -> usize {
        self.inner.bodies.iter().map(|b| b.meshes.len()).sum()
    }

    #[must_use]
    pub fn total_vertices(&self) -> usize {
        self.inner.total_vertices
    }

    #[must_use]
    pub fn total_triangles(&self) -> usize {
        self.inner.total_triangles
    }
}

/// Read-only display frame pushed from any physics backend (Bevy Y-up basis).
#[derive(Resource, Debug, Clone, Default)]
pub struct GooseVisualFrame {
    /// World poses keyed by exact body name (`translation_yup`, `rotation_xyzw_yup`).
    pub poses_by_name: BTreeMap<String, ([f32; 3], [f32; 4])>,
    /// Optional ordered world poses matching `GooseVisualModel::bodies()` (`0..21`).
    pub poses_ordered: Option<Vec<([f32; 3], [f32; 4])>>,
    /// Optional `17x11` height-scan hit points `(hit_pos_yup, rel_height_m)`.
    pub height_scan_hits_yup: Vec<([f32; 3], f32)>,
    /// Optional `[left_foot_force_n, right_foot_force_n]`.
    pub foot_forces_n: [f32; 2],
    /// Optional explicit foot force arrow origins in Bevy Y-up (falls back to ankle_roll pose).
    pub foot_positions_yup: [Option<[f32; 3]>; 2],
}

impl GooseVisualFrame {
    /// Insert or update a single body's display pose in Bevy Y-up coordinates.
    pub fn set_body_pose_yup(
        &mut self,
        body_name: impl Into<String>,
        translation_yup: [f32; 3],
        rotation_xyzw_yup: [f32; 4],
    ) {
        self.poses_by_name
            .insert(body_name.into(), (translation_yup, rotation_xyzw_yup));
    }

    /// Populate poses from parallel `(body_names, poses)` slices (e.g. `GooseBodyFrame`).
    pub fn update_from_named_poses<I>(&mut self, poses: I)
    where
        I: IntoIterator<Item = (String, [f32; 3], [f32; 4])>,
    {
        self.poses_ordered = None;
        for (name, pos, rot) in poses {
            self.poses_by_name.insert(name, (pos, rot));
        }
    }

    fn lookup_pose(&self, index: usize, name: &str) -> Option<([f32; 3], [f32; 4])> {
        if let Some(ordered) = &self.poses_ordered
            && let Some(pose) = ordered.get(index).copied()
        {
            return Some(pose);
        }
        self.poses_by_name.get(name).copied()
    }
}

/// Toggleable `F2` debug Gizmo overlay for Goose's `17x11` scan hits and foot forces.
#[derive(Resource, Debug, Clone)]
pub struct GooseDebugOverlay {
    pub show_height_scan: bool,
    pub show_foot_forces: bool,
    /// Hotkey that toggles both debug overlays (default `Some(KeyCode::F2)`).
    pub toggle_key: Option<KeyCode>,
}

impl Default for GooseDebugOverlay {
    fn default() -> Self {
        Self {
            show_height_scan: false,
            show_foot_forces: false,
            toggle_key: Some(KeyCode::F2),
        }
    }
}

/// Marker component on each spawned Goose body root entity.
#[derive(Component, Debug, Clone)]
pub struct GooseBodyRoot {
    pub index: usize,
    pub name: String,
}

#[derive(Resource)]
struct GooseMaterialHandles {
    shell: Handle<StationMaterial>,
    dark_mechanics: Handle<StationMaterial>,
    tangerine: Handle<StationMaterial>,
    sole_amber: Handle<StationMaterial>,
    grip_rubber: Handle<StationMaterial>,
    ink: Handle<InkMaterial>,
}

impl GooseMaterialHandles {
    fn for_role(&self, role: GoosePartRole) -> &Handle<StationMaterial> {
        match role {
            GoosePartRole::Shell => &self.shell,
            GoosePartRole::DarkMechanics => &self.dark_mechanics,
            GoosePartRole::TangerineAccent => &self.tangerine,
            GoosePartRole::SoleAmber => &self.sole_amber,
            GoosePartRole::GripRubber => &self.grip_rubber,
        }
    }
}

/// Plugin rendering Goose V0.3R3 with Windpass Science Station's URI enamel + ink shaders.
pub struct GooseVisualPlugin;

impl Plugin for GooseVisualPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<MaterialPlugin<StationMaterial>>() {
            app.add_plugins(MaterialPlugin::<StationMaterial>::default());
        }
        if !app.is_plugin_added::<MaterialPlugin<InkMaterial>>() {
            app.add_plugins(MaterialPlugin::<InkMaterial>::default());
        }
        app.init_resource::<GoosePalette>()
            .init_resource::<GooseVisualFrame>()
            .init_resource::<GooseDebugOverlay>()
            .add_systems(Startup, setup_goose_visual)
            .add_systems(Update, (toggle_debug_overlay, sync_goose_palette))
            .add_systems(
                PostUpdate,
                (
                    sync_goose_visual_frame.before(TransformSystems::Propagate),
                    draw_goose_debug_gizmos.after(TransformSystems::Propagate),
                ),
            );
    }
}

fn neutral_station_layout() -> StationLayout {
    StationLayout {
        identity: "goose_standalone".into(),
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

fn make_goose_material(
    base_color: Color,
    perceptual_roughness: f32,
    metallic: f32,
    reflectance: f32,
    layout: &StationLayout,
) -> StationMaterial {
    StationMaterial {
        base: StandardMaterial {
            base_color,
            perceptual_roughness,
            metallic,
            reflectance,
            ..default()
        },
        extension: StationEnamel::new(0, layout).with_hatch_strength(0.065),
    }
}

fn setup_goose_visual(
    mut commands: Commands,
    model: Option<Res<GooseVisualModel>>,
    palette: Res<GoosePalette>,
    station_scene: Option<Res<StationScene>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StationMaterial>>,
    mut inks: ResMut<Assets<InkMaterial>>,
) {
    let Some(model) = model else {
        warn!("GooseVisualPlugin started without GooseVisualModel resource; skipping spawn");
        return;
    };
    let neutral;
    let layout = if let Some(scene) = station_scene.as_deref() {
        &scene.0.layout
    } else {
        neutral = neutral_station_layout();
        &neutral
    };
    let handles = GooseMaterialHandles {
        shell: materials.add(make_goose_material(
            palette.color_for_role(GoosePartRole::Shell),
            0.42,
            0.0,
            0.35,
            layout,
        )),
        dark_mechanics: materials.add(make_goose_material(
            palette.color_for_role(GoosePartRole::DarkMechanics),
            0.58,
            0.15,
            0.35,
            layout,
        )),
        tangerine: materials.add(make_goose_material(
            palette.color_for_role(GoosePartRole::TangerineAccent),
            0.38,
            0.0,
            0.45,
            layout,
        )),
        sole_amber: materials.add(make_goose_material(
            palette.color_for_role(GoosePartRole::SoleAmber),
            0.78,
            0.0,
            0.15,
            layout,
        )),
        grip_rubber: materials.add(make_goose_material(
            palette.color_for_role(GoosePartRole::GripRubber),
            0.90,
            0.0,
            0.10,
            layout,
        )),
        ink: inks.add(InkMaterial::default().with_pixels(0.72)),
    };

    for (index, body) in model.bodies().iter().enumerate() {
        let root = commands
            .spawn((
                Name::new(format!("goose/{}", body.name)),
                GooseBodyRoot {
                    index,
                    name: body.name.clone(),
                },
                Transform {
                    translation: Vec3::from_array(body.rest_translation_yup),
                    rotation: Quat::from_xyzw(
                        body.rest_rotation_xyzw_yup[0],
                        body.rest_rotation_xyzw_yup[1],
                        body.rest_rotation_xyzw_yup[2],
                        body.rest_rotation_xyzw_yup[3],
                    ),
                    ..default()
                },
                Visibility::default(),
            ))
            .id();
        for part in &body.meshes {
            let mesh_handle = meshes.add(part.to_bevy_mesh());
            let local_tf = Transform {
                translation: Vec3::from_array(part.local_translation_yup),
                rotation: Quat::from_xyzw(
                    part.local_rotation_xyzw_yup[0],
                    part.local_rotation_xyzw_yup[1],
                    part.local_rotation_xyzw_yup[2],
                    part.local_rotation_xyzw_yup[3],
                ),
                ..default()
            };
            let main = commands
                .spawn((
                    Name::new(format!("goose/{}/{}", body.name, part.geom_name)),
                    Mesh3d(mesh_handle.clone()),
                    MeshMaterial3d(handles.for_role(part.role).clone()),
                    local_tf,
                ))
                .id();
            commands.entity(root).add_child(main);

            if part.role != GoosePartRole::GripRubber {
                let outline = commands
                    .spawn((
                        Mesh3d(mesh_handle),
                        MeshMaterial3d(handles.ink.clone()),
                        local_tf,
                        NotShadowCaster,
                        NotShadowReceiver,
                    ))
                    .id();
                commands.entity(root).add_child(outline);
            }
        }
    }

    commands.insert_resource(handles);
    info!(
        bodies = model.bodies().len(),
        meshes = model.mesh_count(),
        vertices = model.total_vertices(),
        triangles = model.total_triangles(),
        palette = palette.name(),
        xml_sha256 = %model.xml_sha256(),
        "GOOSE_VISUAL_READY"
    );
}

fn sync_goose_palette(
    palette: Res<GoosePalette>,
    handles: Option<Res<GooseMaterialHandles>>,
    mut materials: ResMut<Assets<StationMaterial>>,
) {
    if !palette.is_changed() {
        return;
    }
    let Some(handles) = handles else {
        return;
    };
    if let Some(mut shell) = materials.get_mut(&handles.shell) {
        shell.base.base_color = palette.color_for_role(GoosePartRole::Shell);
    }
}

fn sync_goose_visual_frame(
    frame: Res<GooseVisualFrame>,
    mut bodies: Query<(&GooseBodyRoot, &mut Transform)>,
) {
    if !frame.is_changed() {
        return;
    }
    for (body, mut transform) in &mut bodies {
        let Some((pos, rot)) = frame.lookup_pose(body.index, &body.name) else {
            continue;
        };
        if !pos.iter().all(|v| v.is_finite()) || !rot.iter().all(|v| v.is_finite()) {
            continue;
        }
        let q = Quat::from_xyzw(rot[0], rot[1], rot[2], rot[3]);
        if q.length_squared() < 1e-8 {
            continue;
        }
        transform.set_if_neq(Transform {
            translation: Vec3::from_array(pos),
            rotation: q.normalize(),
            scale: Vec3::ONE,
        });
    }
}

fn toggle_debug_overlay(
    keys: Option<Res<ButtonInput<KeyCode>>>,
    mut overlay: ResMut<GooseDebugOverlay>,
) {
    let Some(keys) = keys else {
        return;
    };
    if let Some(key) = overlay.toggle_key
        && keys.just_pressed(key)
    {
        let next = !(overlay.show_height_scan || overlay.show_foot_forces);
        overlay.show_height_scan = next;
        overlay.show_foot_forces = next;
    }
}

fn estimate_scan_floor_y_yup(
    hits: &[([f32; 3], f32)],
    torso_pos_rot: Option<([f32; 3], [f32; 4])>,
) -> f32 {
    let mut local_ys: Vec<f32> = Vec::new();
    let mut all_ys: Vec<f32> = Vec::new();
    let yaw_frame = torso_pos_rot.and_then(|(pos, rot_xyzw)| {
        let q_src = engine_to_source_rotation(rot_xyzw).ok()?;
        let yaw = yaw_from_source_quat_wxyz(q_src);
        Some((pos[0], pos[2], yaw.cos(), yaw.sin()))
    });

    for &(pos, _) in hits {
        if !pos.iter().all(|v| v.is_finite()) {
            continue;
        }
        all_ys.push(pos[1]);
        if let Some((rx, rz, c, s)) = yaw_frame {
            // Engine Y-up [x, y, z] -> source XY [x, -z], then inverse yaw into torso-local frame.
            let dsx = pos[0] - rx;
            let dsy = -(pos[2] - rz);
            let lx = c * dsx + s * dsy;
            let ly = -s * dsx + c * dsy;
            if lx.abs() <= 0.30 && ly.abs() <= 0.30 {
                local_ys.push(pos[1]);
            }
        }
    }

    let pool = if !local_ys.is_empty() {
        &mut local_ys
    } else {
        &mut all_ys
    };
    if pool.is_empty() {
        return 0.0;
    }
    pool.sort_by(f32::total_cmp);
    let mid = pool.len() / 2;
    let med = if pool.len().is_multiple_of(2) {
        0.5 * (pool[mid - 1] + pool[mid])
    } else {
        pool[mid]
    };
    if med.is_finite() { med } else { 0.0 }
}

fn scan_dot_color(rel_floor_h: f32) -> Color {
    // Color ramp relative to local floor median: green = nominal floor, yellow = raised step, red = drop.
    if rel_floor_h < -0.06 {
        Color::srgb(0.95, 0.22, 0.20)
    } else if rel_floor_h > 0.03 {
        Color::srgb(0.98, 0.80, 0.16)
    } else {
        Color::srgb(0.20, 0.88, 0.42)
    }
}

fn draw_goose_debug_gizmos(
    overlay: Res<GooseDebugOverlay>,
    frame: Res<GooseVisualFrame>,
    bodies: Query<(&GooseBodyRoot, &GlobalTransform)>,
    mut gizmos: Gizmos,
) {
    if overlay.show_height_scan {
        let torso_pos_rot = frame.lookup_pose(0, "torso").or_else(|| {
            bodies.iter().find_map(|(body, global)| {
                if body.name == "torso" {
                    let (_, rot, trans) = global.to_scale_rotation_translation();
                    Some((trans.to_array(), rot.to_array()))
                } else {
                    None
                }
            })
        });
        let estimated_floor_y =
            estimate_scan_floor_y_yup(&frame.height_scan_hits_yup, torso_pos_rot);
        for &(pos, _) in &frame.height_scan_hits_yup {
            if !pos.iter().all(|v| v.is_finite()) {
                continue;
            }
            let color = scan_dot_color(pos[1] - estimated_floor_y);
            gizmos.sphere(Isometry3d::from_translation(Vec3::from_array(pos)), 0.011, color);
        }
    }
    if overlay.show_foot_forces {
        let mut fallback = [None, None];
        for (body, global) in &bodies {
            if body.name == "left_ankle_roll" {
                fallback[0] = Some(global.translation());
            } else if body.name == "right_ankle_roll" {
                fallback[1] = Some(global.translation());
            }
        }
        let colors = [
            Color::srgb(0.18, 0.72, 0.98),
            Color::srgb(1.00, 0.52, 0.16),
        ];
        for i in 0..2 {
            let f_n = frame.foot_forces_n[i];
            if !f_n.is_finite() || f_n <= 0.5 {
                continue;
            }
            let Some(origin) = frame.foot_positions_yup[i].map(Vec3::from_array).or(fallback[i])
            else {
                continue;
            };
            let len = (f_n * 0.0022).clamp(0.02, 0.55);
            gizmos.arrow(origin, origin + Vec3::Y * len, colors[i]);
        }
    }
}

fn classify_part_role(geom_name: &str, mesh_name: &str) -> GoosePartRole {
    let key = if !geom_name.is_empty() {
        geom_name
    } else {
        mesh_name
    };
    if key.contains("grip_cassette_pad") || key.contains("grip_plane") {
        GoosePartRole::GripRubber
    } else if key.contains("flat_rounded_sole") {
        GoosePartRole::SoleAmber
    } else if key.contains("shoe") || key.contains("bill_shell") {
        GoosePartRole::TangerineAccent
    } else if key.contains("housing")
        || key.contains("bearing_cover")
        || key.contains("neck_pitch_transition")
        || key.contains("neck_mid_pitch_shell")
        || key.contains("shin_back")
    {
        GoosePartRole::DarkMechanics
    } else {
        GoosePartRole::Shell
    }
}

// ---------------------------------------------------------------------------
// Minimal pure-Rust MuJoCo XML + Wavefront OBJ parsers (read-only, zero extra deps)
// ---------------------------------------------------------------------------

struct MeshAsset {
    file: String,
    scale: [f32; 3],
}

struct ParsedGeom {
    name: String,
    geom_type: Option<String>,
    mesh: Option<String>,
    group: Option<u32>,
    pos: [f32; 3],
    quat_wxyz: [f32; 4],
}

struct ParsedBody {
    name: String,
    rest_translation_yup: [f32; 3],
    rest_rotation_xyzw_yup: [f32; 4],
    geoms: Vec<ParsedGeom>,
}

struct RawObjMesh {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

fn parse_robot_xml(xml: &str) -> Result<(HashMap<String, MeshAsset>, Vec<ParsedBody>), String> {
    let mut mesh_assets = HashMap::new();
    let mut bodies = Vec::new();
    let mut body_stack: Vec<(usize, Vec3, Quat)> = Vec::new(); // (body_idx, world_pos_src, world_rot_src)
    let mut in_worldbody = false;

    let mut pos = 0usize;
    let bytes = xml.as_bytes();
    while let Some(rel_lt) = xml[pos..].find('<') {
        let start = pos + rel_lt;
        if xml[start..].starts_with("<!--") {
            let end = xml[start + 4..]
                .find("-->")
                .ok_or_else(|| "unterminated XML comment".to_owned())?;
            pos = start + 4 + end + 3;
            continue;
        }
        if xml[start..].starts_with("<?") {
            let end = xml[start + 2..]
                .find("?>")
                .ok_or_else(|| "unterminated XML processing instruction".to_owned())?;
            pos = start + 2 + end + 2;
            continue;
        }
        let rel_gt = xml[start + 1..]
            .find('>')
            .ok_or_else(|| "unterminated XML tag".to_owned())?;
        let raw_tag = xml[start + 1..start + 1 + rel_gt].trim();
        pos = start + 1 + rel_gt + 1;
        let _ = bytes;

        if let Some(closing) = raw_tag.strip_prefix('/') {
            let name = closing.trim();
            if name == "worldbody" {
                in_worldbody = false;
            } else if name == "body" && in_worldbody {
                body_stack.pop();
            }
            continue;
        }
        let (tag_body, self_closing) = if let Some(stripped) = raw_tag.strip_suffix('/') {
            (stripped.trim(), true)
        } else {
            (raw_tag, false)
        };
        let split_at = tag_body
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(tag_body.len());
        let tag_name = &tag_body[..split_at];
        let attrs = parse_xml_attrs(&tag_body[split_at..])?;

        match tag_name {
            "mesh" => {
                if let (Some(name), Some(file)) = (attrs.get("name"), attrs.get("file")) {
                    let scale = if let Some(s) = attrs.get("scale") {
                        parse_vec3(s, "mesh scale")?
                    } else {
                        [1.0, 1.0, 1.0]
                    };
                    mesh_assets.insert(
                        name.clone(),
                        MeshAsset {
                            file: file.clone(),
                            scale,
                        },
                    );
                }
            }
            "worldbody" => {
                if !self_closing {
                    in_worldbody = true;
                }
            }
            "body" if in_worldbody => {
                let name = attrs
                    .get("name")
                    .cloned()
                    .ok_or_else(|| "<body> missing name attribute".to_owned())?;
                let local_p = if let Some(s) = attrs.get("pos") {
                    Vec3::from_array(parse_vec3(s, "body pos")?)
                } else {
                    Vec3::ZERO
                };
                let local_q = if let Some(s) = attrs.get("quat") {
                    let [w, x, y, z] = parse_vec4(s, "body quat")?;
                    Quat::from_xyzw(x, y, z, w).normalize()
                } else {
                    Quat::IDENTITY
                };
                let (world_p, world_q) = if let Some(&(_, parent_p, parent_q)) = body_stack.last() {
                    (parent_p + parent_q * local_p, (parent_q * local_q).normalize())
                } else {
                    (local_p, local_q)
                };
                let rest_t = source_to_engine_vector(world_p.to_array());
                let rest_q = source_to_engine_rotation([world_q.w, world_q.x, world_q.y, world_q.z])
                    .map_err(|e| format!("invalid rest rotation for body '{name}': {e}"))?;
                let idx = bodies.len();
                bodies.push(ParsedBody {
                    name,
                    rest_translation_yup: rest_t,
                    rest_rotation_xyzw_yup: rest_q,
                    geoms: Vec::new(),
                });
                if !self_closing {
                    body_stack.push((idx, world_p, world_q));
                }
            }
            "geom" if in_worldbody => {
                let Some(&(body_idx, _, _)) = body_stack.last() else {
                    continue;
                };
                let geom = ParsedGeom {
                    name: attrs.get("name").cloned().unwrap_or_default(),
                    geom_type: attrs.get("type").cloned(),
                    mesh: attrs.get("mesh").cloned(),
                    group: match attrs.get("group") {
                        Some(g) => Some(
                            g.parse::<u32>()
                                .map_err(|_| format!("invalid geom group '{g}'"))?,
                        ),
                        None => None,
                    },
                    pos: if let Some(s) = attrs.get("pos") {
                        parse_vec3(s, "geom pos")?
                    } else {
                        [0.0, 0.0, 0.0]
                    },
                    quat_wxyz: if let Some(s) = attrs.get("quat") {
                        let q = parse_vec4(s, "geom quat")?;
                        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                        if !len.is_finite() || len < 1e-6 {
                            return Err("degenerate geom quat in robot.xml".into());
                        }
                        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
                    } else {
                        [1.0, 0.0, 0.0, 0.0]
                    },
                };
                bodies[body_idx].geoms.push(geom);
            }
            _ => {}
        }
    }
    Ok((mesh_assets, bodies))
}

fn parse_xml_attrs(input: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    let chars = input.as_bytes();
    let mut i = 0;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let k_start = i;
        while i < chars.len() && !chars[i].is_ascii_whitespace() && chars[i] != b'=' {
            i += 1;
        }
        let key = input[k_start..i].to_owned();
        while i < chars.len() && chars[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= chars.len() || chars[i] != b'=' {
            return Err(format!("expected '=' after XML attribute '{key}'"));
        }
        i += 1;
        while i < chars.len() && chars[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= chars.len() || (chars[i] != b'"' && chars[i] != b'\'') {
            return Err(format!("expected quoted value for XML attribute '{key}'"));
        }
        let quote = chars[i];
        i += 1;
        let v_start = i;
        while i < chars.len() && chars[i] != quote {
            i += 1;
        }
        if i >= chars.len() {
            return Err(format!("unterminated XML attribute '{key}'"));
        }
        map.insert(key, input[v_start..i].to_owned());
        i += 1;
    }
    Ok(map)
}

fn parse_vec3(s: &str, label: &str) -> Result<[f32; 3], String> {
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(format!("{label} expected 3 floats, got '{s}'"));
    }
    let x = parts[0]
        .parse::<f32>()
        .map_err(|_| format!("invalid {label}: '{s}'"))?;
    let y = parts[1]
        .parse::<f32>()
        .map_err(|_| format!("invalid {label}: '{s}'"))?;
    let z = parts[2]
        .parse::<f32>()
        .map_err(|_| format!("invalid {label}: '{s}'"))?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(format!("non-finite {label}: '{s}'"));
    }
    Ok([x, y, z])
}

fn parse_vec4(s: &str, label: &str) -> Result<[f32; 4], String> {
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() != 4 {
        return Err(format!("{label} expected 4 floats, got '{s}'"));
    }
    let mut out = [0.0; 4];
    for (i, p) in parts.iter().enumerate() {
        out[i] = p
            .parse::<f32>()
            .map_err(|_| format!("invalid {label}: '{s}'"))?;
        if !out[i].is_finite() {
            return Err(format!("non-finite {label}: '{s}'"));
        }
    }
    Ok(out)
}

fn load_obj_yup(path: &Path, scale: [f32; 3]) -> Result<RawObjMesh, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read OBJ {}: {e}", path.display()))?;
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut aabb_min = [f32::INFINITY; 3];
    let mut aabb_max = [f32::NEG_INFINITY; 3];

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("v ") {
            let mut it = rest.split_whitespace();
            let x = it
                .next()
                .ok_or_else(|| format!("{}:{}: missing v.x", path.display(), line_no + 1))?
                .parse::<f32>()
                .map_err(|_| format!("{}:{}: bad v.x", path.display(), line_no + 1))?
                * scale[0];
            let y = it
                .next()
                .ok_or_else(|| format!("{}:{}: missing v.y", path.display(), line_no + 1))?
                .parse::<f32>()
                .map_err(|_| format!("{}:{}: bad v.y", path.display(), line_no + 1))?
                * scale[1];
            let z = it
                .next()
                .ok_or_else(|| format!("{}:{}: missing v.z", path.display(), line_no + 1))?
                .parse::<f32>()
                .map_err(|_| format!("{}:{}: bad v.z", path.display(), line_no + 1))?
                * scale[2];
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(format!("{}:{}: non-finite vertex", path.display(), line_no + 1));
            }
            // Proper rotation (det = +1) from MuJoCo Z-up to Bevy Y-up preserves CCW winding.
            let p = source_to_engine_vector([x, y, z]);
            for axis in 0..3 {
                aabb_min[axis] = aabb_min[axis].min(p[axis]);
                aabb_max[axis] = aabb_max[axis].max(p[axis]);
            }
            positions.push(p);
        } else if let Some(rest) = line.strip_prefix("f ") {
            let mut face_verts = Vec::with_capacity(4);
            let n_verts = positions.len() as i64;
            for tok in rest.split_whitespace() {
                let v_str = tok.split('/').next().unwrap_or(tok);
                let raw_idx = v_str
                    .parse::<i64>()
                    .map_err(|_| format!("{}:{}: bad face index '{tok}'", path.display(), line_no + 1))?;
                let resolved = if raw_idx > 0 {
                    raw_idx - 1
                } else if raw_idx < 0 {
                    n_verts + raw_idx
                } else {
                    return Err(format!("{}:{}: zero OBJ index", path.display(), line_no + 1));
                };
                if resolved < 0 || resolved >= n_verts {
                    return Err(format!(
                        "{}:{}: face index {raw_idx} out of bounds (verts={n_verts})",
                        path.display(),
                        line_no + 1
                    ));
                }
                face_verts.push(resolved as u32);
            }
            if face_verts.len() < 3 {
                return Err(format!(
                    "{}:{}: face has fewer than 3 vertices",
                    path.display(),
                    line_no + 1
                ));
            }
            for k in 1..(face_verts.len() - 1) {
                indices.push(face_verts[0]);
                indices.push(face_verts[k]);
                indices.push(face_verts[k + 1]);
            }
        }
    }

    if positions.is_empty() || indices.is_empty() {
        return Err(format!("OBJ {} has no geometry", path.display()));
    }

    // Area-weighted smooth vertex normals (zero-area degenerate triangles never produce NaNs).
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let n = (p1 - p0).cross(p2 - p0);
        if n.is_finite() {
            accum[i0] += n;
            accum[i1] += n;
            accum[i2] += n;
        }
    }
    let normals = accum
        .into_iter()
        .map(|n| {
            let len_sq = n.length_squared();
            if len_sq > 1e-20 && len_sq.is_finite() {
                (n / len_sq.sqrt()).to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect();

    Ok(RawObjMesh {
        positions,
        normals,
        indices,
        aabb_min,
        aabb_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_frame_palette_and_f2_toggle_work_without_gpu() {
        let mut world = World::new();
        let mut materials = Assets::<StationMaterial>::default();
        let mut inks = Assets::<InkMaterial>::default();
        let layout = neutral_station_layout();
        let shell_handle = materials.add(make_goose_material(
            GoosePalette::Cream.shell_color(),
            0.42,
            0.0,
            0.35,
            &layout,
        ));
        let other = materials.add(make_goose_material(Color::BLACK, 0.5, 0.0, 0.2, &layout));
        let ink = inks.add(InkMaterial::default());
        world.insert_resource(materials);
        world.insert_resource(GoosePalette::Cream);
        world.insert_resource(GooseMaterialHandles {
            shell: shell_handle.clone(),
            dark_mechanics: other.clone(),
            tangerine: other.clone(),
            sole_amber: other.clone(),
            grip_rubber: other,
            ink,
        });
        let mut frame = GooseVisualFrame::default();
        frame.set_body_pose_yup("torso", [1.5, 0.32, -0.4], [0.0, 0.0, 0.0, 1.0]);
        world.insert_resource(frame);
        world.insert_resource(GooseDebugOverlay::default());
        world.insert_resource(ButtonInput::<KeyCode>::default());

        let torso = world
            .spawn((
                GooseBodyRoot {
                    index: 0,
                    name: "torso".into(),
                },
                Transform::default(),
            ))
            .id();

        let sys_frame = world.register_system(sync_goose_visual_frame);
        let sys_pal = world.register_system(sync_goose_palette);
        let sys_f2 = world.register_system(toggle_debug_overlay);

        world.run_system(sys_frame).unwrap();
        assert_eq!(
            world.get::<Transform>(torso).unwrap().translation,
            Vec3::new(1.5, 0.32, -0.4)
        );
        // Repeated unchanged frame must not dirty Transform.
        world.clear_trackers();
        world.run_system(sys_frame).unwrap();
        assert!(!world.entity(torso).get_ref::<Transform>().unwrap().is_changed());

        // Hot-switching palette updates only the shared shell material color.
        world.resource_mut::<GoosePalette>().clone_from(&GoosePalette::Sky);
        world.run_system(sys_pal).unwrap();
        let shell_mat = world
            .resource::<Assets<StationMaterial>>()
            .get(&shell_handle)
            .unwrap();
        assert_eq!(
            shell_mat.base.base_color.to_srgba(),
            GoosePalette::Sky.shell_color().to_srgba()
        );

        // Pressing F2 toggles both overlays on and off.
        world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F2);
        world.run_system(sys_f2).unwrap();
        assert!(world.resource::<GooseDebugOverlay>().show_height_scan);
        assert!(world.resource::<GooseDebugOverlay>().show_foot_forces);
        world.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::F2);
        world.run_system(sys_f2).unwrap();
        assert!(!world.resource::<GooseDebugOverlay>().show_height_scan);
        assert!(!world.resource::<GooseDebugOverlay>().show_foot_forces);
    }

    #[test]
    fn fallen_height_scan_colors_relative_to_estimated_floor_median() {
        // Simulate fallen Goose at root_y = 0.14 m over flat floor (y = 0.0, so hit_y - root_y = -0.14)
        // with one raised step ahead (+0.08 m) and one drop (-0.15 m).
        let mut hits = Vec::new();
        for ix in 0..7 {
            for iz in -3..=3 {
                let x = (ix as f32 - 2.0) * 0.10;
                let z = (iz as f32) * 0.10;
                let y = if ix == 6 {
                    0.08
                } else if ix == 5 {
                    -0.15
                } else {
                    0.0
                };
                hits.push(([x, y, z], y - 0.14));
            }
        }
        let torso_rot = Quat::from_rotation_z(95_f32.to_radians()).to_array();
        let floor_y = estimate_scan_floor_y_yup(&hits, Some(([0.0, 0.14, 0.0], torso_rot)));
        assert!(floor_y.abs() < 1e-5, "expected flat floor median 0.0, got {floor_y}");
        assert_eq!(scan_dot_color(0.0 - floor_y), Color::srgb(0.20, 0.88, 0.42));
        assert_eq!(scan_dot_color(0.08 - floor_y), Color::srgb(0.98, 0.80, 0.16));
        assert_eq!(scan_dot_color(-0.15 - floor_y), Color::srgb(0.95, 0.22, 0.20));
        // Empty input safely yields 0.0.
        assert_eq!(estimate_scan_floor_y_yup(&[], None), 0.0);
    }
}
