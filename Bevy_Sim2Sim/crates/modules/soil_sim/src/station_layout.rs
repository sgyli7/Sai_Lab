//! Engine-agnostic Windpass Science Station collider extractor and curated
//! spawn/teleport presets (pure Rust, zero `bevy`/`ron`/`gltf` dependencies).
//!
//! Coordinates are right-handed Y-up metres matching `science_station.glb` and
//! `science_station_layout.ron` directly (never apply the robot MJCF transform).

use crate::error::SoilSimError;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Minimum lower-bound height (m) above ground at which non-ground colliders
/// are classified as [`StationLayerKind::Overhang`] so Goose's `17x11` height
/// scan ignores roofs, beams, canopies, and doorway lintels cleanly.
pub const OVERHANG_MIN_CLEARANCE_Y_M: f32 = 1.35;

/// Physics layer classification for extracted static station colliders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StationLayerKind {
    /// Ground, plaza slabs, ramps, steps, walls, and obstacles (`LAYER_STATIC_FLOOR = 0`).
    WalkableFloor,
    /// Roofs, canopies, overhead beams, and lintels (`LAYER_OVERHANG = 2`).
    Overhang,
}

impl StationLayerKind {
    /// Corresponding `sai_jolt.h` object layer index.
    pub const fn jolt_layer_index(self) -> u32 {
        match self {
            StationLayerKind::WalkableFloor => 0,
            StationLayerKind::Overhang => 2,
        }
    }
}

/// Geometry payload for an extracted static station collider in world Y-up metres.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StationColliderGeometry {
    Box {
        half_extents: [f32; 3],
    },
    ConvexHull {
        vertices: Vec<[f32; 3]>,
    },
    TriangleMesh {
        vertices: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
    },
}

/// Extracted static station collider definition ready for Jolt ingestion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StationColliderDef {
    pub owner: String,
    pub tag: String,
    pub layer: StationLayerKind,
    /// World-space translation (Y-up m). Zero for raw world-space GLB meshes.
    pub position: [f32; 3],
    /// World-space quaternion `xyzw`. Identity for raw world-space GLB meshes.
    pub rotation: [f32; 4],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub geometry: StationColliderGeometry,
}

/// Curated spawn/teleport anchor in the unified Windpass + Earthworks playground.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StationSpawnPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub position: [f32; 3],
    /// Facing yaw in radians (Y-up, `0` = `+X`, `pi/2` = `-Z`).
    pub yaw_rad: f32,
}

/// Curated spawn/teleport coordinates grounded in `science_station_layout.ron`.
pub const WINDPASS_SPAWN_PRESETS: [StationSpawnPreset; 4] = [
    StationSpawnPreset {
        id: "main_plaza",
        label: "Main Plaza",
        position: [0.0, 0.0, 6.8],
        yaw_rad: std::f32::consts::FRAC_PI_2,
    },
    StationSpawnPreset {
        id: "ramp",
        label: "Ramp",
        position: [-12.0, 0.0, 1.5],
        yaw_rad: std::f32::consts::PI,
    },
    StationSpawnPreset {
        id: "platform_steps",
        label: "Platform Steps",
        position: [15.0, 0.0, 4.0],
        yaw_rad: 0.0,
    },
    StationSpawnPreset {
        id: "earthworks_yard",
        label: "Earthworks Yard",
        position: [0.0, 0.0, -2.5],
        yaw_rad: std::f32::consts::FRAC_PI_2,
    },
];

/// Waypoints along the Windpass ramp/ridge (`science_station_layout.ron`).
pub const WINDPASS_RIDGE_WAYPOINTS: [[f32; 3]; 4] = [
    [-12.0, 0.0, 1.5],
    [-21.0, 0.0, 1.5],
    [-28.0, 0.6, -9.0],
    [-35.5, 1.1, -16.0],
];

/// Classify a static collider into `WalkableFloor` vs `Overhang`.
///
/// Any collider tagged with overhead semantics (`shade`, `canopy`, `roof`,
/// `beam`, `lintel`, `overhang`, `ceiling`) or suspended strictly above
/// [`OVERHANG_MIN_CLEARANCE_Y_M`] (`1.35 m`, above the `1.1 m` ridge top and
/// well above Goose's `0.42 m` standing height) routes to `Overhang`.
pub fn classify_station_layer(aabb_min: [f32; 3], aabb_max: [f32; 3], tag: &str) -> StationLayerKind {
    let lower = tag.to_ascii_lowercase();
    if lower == "ridge_shared_terrain" || lower.contains("floor") {
        return StationLayerKind::WalkableFloor;
    }
    let is_overhead_tag = [
        "shade",
        "canopy",
        "roof",
        "beam",
        "lintel",
        "overhang",
        "ceiling",
        "eave",
        "soffit",
        "header",
        "portal_head",
        "coping",
        "spandrel",
    ]
    .iter()
    .any(|kw| lower.contains(kw));
    if is_overhead_tag && aabb_max[1] > 0.60 {
        return StationLayerKind::Overhang;
    }
    if aabb_min[1] >= OVERHANG_MIN_CLEARANCE_Y_M {
        return StationLayerKind::Overhang;
    }
    StationLayerKind::WalkableFloor
}

/// Build a classified [`StationColliderDef`] from an axis-aligned box.
pub fn box_collider_def(
    owner: impl Into<String>,
    tag: impl Into<String>,
    center: [f32; 3],
    half_extents: [f32; 3],
) -> StationColliderDef {
    let owner = owner.into();
    let tag = tag.into();
    let aabb_min = [
        center[0] - half_extents[0],
        center[1] - half_extents[1],
        center[2] - half_extents[2],
    ];
    let aabb_max = [
        center[0] + half_extents[0],
        center[1] + half_extents[1],
        center[2] + half_extents[2],
    ];
    let layer = classify_station_layer(aabb_min, aabb_max, &tag);
    StationColliderDef {
        owner,
        tag,
        layer,
        position: center,
        rotation: [0.0, 0.0, 0.0, 1.0],
        aabb_min,
        aabb_max,
        geometry: StationColliderGeometry::Box { half_extents },
    }
}

/// Load and classify all static Windpass Science Station colliders directly from
/// `<asset_root>/game/dynamic_assets/game_data/science_station.ron` and
/// `<asset_root>/game/arts/environment/models/science_station.glb`.
pub fn load_windpass_static_colliders(asset_root: &Path) -> Result<Vec<StationColliderDef>, SoilSimError> {
    let manifest_path = asset_root.join("game/dynamic_assets/game_data/science_station.ron");
    let glb_path = asset_root.join("game/arts/environment/models/science_station.glb");
    let manifest_text = fs::read_to_string(&manifest_path)
        .map_err(|e| SoilSimError::StationAsset(format!("{}: {e}", manifest_path.display())))?;
    let glb_bytes = fs::read(&glb_path)
        .map_err(|e| SoilSimError::StationAsset(format!("{}: {e}", glb_path.display())))?;

    let records = parse_ron_colliders(&manifest_text)?;
    let glb = parse_glb(&glb_bytes)?;

    let mut out = Vec::new();
    for rec in records {
        if rec.owner != "station" {
            continue;
        }
        let (vertices, indices) = glb.read_mesh(rec.mesh)?;
        if vertices.is_empty() {
            continue;
        }
        let (aabb_min, aabb_max) = compute_aabb(&vertices);
        let tag = if rec.tag.is_empty() {
            "source".to_string()
        } else {
            rec.tag
        };
        let layer = classify_station_layer(aabb_min, aabb_max, &tag);
        let geometry = match rec.kind.as_str() {
            "convex" => StationColliderGeometry::ConvexHull { vertices },
            "triangles" => {
                if indices.len() % 3 != 0 || indices.iter().any(|&i| i as usize >= vertices.len()) {
                    return Err(SoilSimError::StationAsset(format!(
                        "invalid triangle indices for station collider mesh {}",
                        rec.mesh
                    )));
                }
                StationColliderGeometry::TriangleMesh {
                    vertices,
                    indices: indices
                        .chunks_exact(3)
                        .map(|t| [t[0], t[1], t[2]])
                        .collect(),
                }
            }
            other => {
                return Err(SoilSimError::StationAsset(format!(
                    "unsupported collider kind `{other}` on mesh {}",
                    rec.mesh
                )));
            }
        };
        out.push(StationColliderDef {
            owner: rec.owner,
            tag,
            layer,
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            aabb_min,
            aabb_max,
            geometry,
        });
    }
    Ok(out)
}

/// Counts of extracted colliders per layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StationLayerCounts {
    pub walkable_floor: usize,
    pub overhang: usize,
}

pub fn count_by_layer(colliders: &[StationColliderDef]) -> StationLayerCounts {
    let mut counts = StationLayerCounts::default();
    for c in colliders {
        match c.layer {
            StationLayerKind::WalkableFloor => counts.walkable_floor += 1,
            StationLayerKind::Overhang => counts.overhang += 1,
        }
    }
    counts
}

fn compute_aabb(vertices: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for i in 0..3 {
            min_v[i] = min_v[i].min(v[i]);
            max_v[i] = max_v[i].max(v[i]);
        }
    }
    (min_v, max_v)
}

struct RonColliderRecord {
    mesh: usize,
    kind: String,
    owner: String,
    tag: String,
}

fn parse_ron_colliders(text: &str) -> Result<Vec<RonColliderRecord>, SoilSimError> {
    let key = "colliders:[";
    let start = text
        .find(key)
        .ok_or_else(|| SoilSimError::StationAsset("missing `colliders:[` in station RON".into()))?
        + key.len();
    let rest = &text[start..];
    let end = rest
        .find(']')
        .ok_or_else(|| SoilSimError::StationAsset("unterminated `colliders:[` in station RON".into()))?;
    let slice = &rest[..end];

    let mut out = Vec::new();
    let bytes = slice.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let Some(rel_open) = slice[pos..].find('(') else {
            break;
        };
        let tuple_start = pos + rel_open + 1;
        let Some(rel_close) = slice[tuple_start..].find(')') else {
            return Err(SoilSimError::StationAsset("unterminated collider tuple".into()));
        };
        let tuple = &slice[tuple_start..tuple_start + rel_close];
        pos = tuple_start + rel_close + 1;

        let mesh = extract_ron_usize(tuple, "mesh:")?;
        let kind = extract_ron_string(tuple, "kind:")?;
        let owner = extract_ron_string(tuple, "owner:")?;
        let tag = extract_ron_string(tuple, "tag:").unwrap_or_default();
        out.push(RonColliderRecord {
            mesh,
            kind,
            owner,
            tag,
        });
    }
    Ok(out)
}

fn extract_ron_usize(tuple: &str, key: &str) -> Result<usize, SoilSimError> {
    let start = tuple
        .find(key)
        .ok_or_else(|| SoilSimError::StationAsset(format!("missing `{key}` in `{tuple}`")))?
        + key.len();
    let digits: String = tuple[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits
        .parse::<usize>()
        .map_err(|e| SoilSimError::StationAsset(format!("bad `{key}` in `{tuple}`: {e}")))
}

fn extract_ron_string(tuple: &str, key: &str) -> Result<String, SoilSimError> {
    let start = tuple
        .find(key)
        .ok_or_else(|| SoilSimError::StationAsset(format!("missing `{key}` in `{tuple}`")))?
        + key.len();
    let s = tuple[start..].trim_start();
    let Some(stripped) = s.strip_prefix('"') else {
        return Err(SoilSimError::StationAsset(format!("expected quoted `{key}` in `{tuple}`")));
    };
    let end = stripped
        .find('"')
        .ok_or_else(|| SoilSimError::StationAsset(format!("unterminated quoted `{key}` in `{tuple}`")))?;
    Ok(stripped[..end].to_string())
}

// --- Minimal zero-dependency GLB (glTF 2.0 binary) mesh reader ---

struct ParsedGlb<'a> {
    json: JsonVal,
    bin: &'a [u8],
}

impl<'a> ParsedGlb<'a> {
    fn read_mesh(&self, mesh_idx: usize) -> Result<(Vec<[f32; 3]>, Vec<u32>), SoilSimError> {
        let meshes = self
            .json
            .get("meshes")
            .and_then(JsonVal::as_array)
            .ok_or_else(|| SoilSimError::StationAsset("GLB missing `meshes`".into()))?;
        let mesh = meshes.get(mesh_idx).ok_or_else(|| {
            SoilSimError::StationAsset(format!("GLB mesh index {mesh_idx} out of range"))
        })?;
        let prim = mesh
            .get("primitives")
            .and_then(JsonVal::as_array)
            .and_then(|arr| arr.first())
            .ok_or_else(|| SoilSimError::StationAsset(format!("GLB mesh {mesh_idx} empty")))?;
        let pos_acc_idx = prim
            .get("attributes")
            .and_then(|a| a.get("POSITION"))
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| {
                SoilSimError::StationAsset(format!("GLB mesh {mesh_idx} missing POSITION"))
            })?;
        let positions = self.read_vec3_f32(pos_acc_idx)?;
        let indices = if let Some(idx_acc_idx) = prim.get("indices").and_then(JsonVal::as_usize) {
            self.read_indices_u32(idx_acc_idx)?
        } else {
            Vec::new()
        };
        Ok((positions, indices))
    }

    fn accessor_slice(&self, acc_idx: usize) -> Result<(&[u8], usize, u32, usize), SoilSimError> {
        let accessors = self
            .json
            .get("accessors")
            .and_then(JsonVal::as_array)
            .ok_or_else(|| SoilSimError::StationAsset("GLB missing `accessors`".into()))?;
        let views = self
            .json
            .get("bufferViews")
            .and_then(JsonVal::as_array)
            .ok_or_else(|| SoilSimError::StationAsset("GLB missing `bufferViews`".into()))?;
        let acc = accessors
            .get(acc_idx)
            .ok_or_else(|| SoilSimError::StationAsset(format!("accessor {acc_idx} missing")))?;
        let view_idx = acc
            .get("bufferView")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| SoilSimError::StationAsset("accessor missing bufferView".into()))?;
        let count = acc
            .get("count")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| SoilSimError::StationAsset("accessor missing count".into()))?;
        let comp_type = acc
            .get("componentType")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| SoilSimError::StationAsset("accessor missing componentType".into()))?
            as u32;
        let acc_off = acc.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);

        let view = views
            .get(view_idx)
            .ok_or_else(|| SoilSimError::StationAsset(format!("bufferView {view_idx} missing")))?;
        let view_off = view.get("byteOffset").and_then(JsonVal::as_usize).unwrap_or(0);
        let view_len = view
            .get("byteLength")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| SoilSimError::StationAsset("bufferView missing byteLength".into()))?;
        let stride = view.get("byteStride").and_then(JsonVal::as_usize).unwrap_or(0);
        let start = view_off
            .checked_add(acc_off)
            .ok_or_else(|| SoilSimError::StationAsset("GLB buffer offset overflow".into()))?;
        let end = view_off
            .checked_add(view_len)
            .ok_or_else(|| SoilSimError::StationAsset("GLB buffer end overflow".into()))?;
        if end > self.bin.len() || start > end {
            return Err(SoilSimError::StationAsset("GLB bufferView out of bounds".into()));
        }
        Ok((&self.bin[start..end], count, comp_type, stride))
    }

    fn read_vec3_f32(&self, acc_idx: usize) -> Result<Vec<[f32; 3]>, SoilSimError> {
        let (data, count, comp_type, stride) = self.accessor_slice(acc_idx)?;
        if comp_type != 5126 {
            return Err(SoilSimError::StationAsset(format!(
                "unsupported POSITION componentType {comp_type}"
            )));
        }
        let step = if stride == 0 { 12 } else { stride };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = i * step;
            if off + 12 > data.len() {
                return Err(SoilSimError::StationAsset("truncated POSITION accessor".into()));
            }
            let x = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            let y = f32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
            let z = f32::from_le_bytes([data[off + 8], data[off + 9], data[off + 10], data[off + 11]]);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(SoilSimError::StationAsset("non-finite vertex in GLB".into()));
            }
            out.push([x, y, z]);
        }
        Ok(out)
    }

    fn read_indices_u32(&self, acc_idx: usize) -> Result<Vec<u32>, SoilSimError> {
        let (data, count, comp_type, stride) = self.accessor_slice(acc_idx)?;
        let elem_sz = match comp_type {
            5121 => 1, // UNSIGNED_BYTE
            5123 => 2, // UNSIGNED_SHORT
            5125 => 4, // UNSIGNED_INT
            _ => {
                return Err(SoilSimError::StationAsset(format!(
                    "unsupported index componentType {comp_type}"
                )));
            }
        };
        let step = if stride == 0 { elem_sz } else { stride };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = i * step;
            if off + elem_sz > data.len() {
                return Err(SoilSimError::StationAsset("truncated index accessor".into()));
            }
            let val = match comp_type {
                5121 => u32::from(data[off]),
                5123 => u32::from(u16::from_le_bytes([data[off], data[off + 1]])),
                5125 => u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]),
                _ => unreachable!(),
            };
            out.push(val);
        }
        Ok(out)
    }
}

fn parse_glb(bytes: &[u8]) -> Result<ParsedGlb<'_>, SoilSimError> {
    if bytes.len() < 12 {
        return Err(SoilSimError::StationAsset("GLB too short".into()));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if magic != 0x4654_6C67 || version != 2 {
        return Err(SoilSimError::StationAsset("invalid GLB magic or version".into()));
    }
    let mut off = 12_usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while off + 8 <= bytes.len() {
        let len = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
        let kind = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        off += 8;
        if off + len > bytes.len() {
            return Err(SoilSimError::StationAsset("truncated GLB chunk".into()));
        }
        match kind {
            0x4E4F_534A => json_chunk = Some(&bytes[off..off + len]),
            0x004E_4942 => bin_chunk = Some(&bytes[off..off + len]),
            _ => {}
        }
        off += len;
    }
    let json_bytes = json_chunk.ok_or_else(|| SoilSimError::StationAsset("GLB missing JSON chunk".into()))?;
    let bin = bin_chunk.ok_or_else(|| SoilSimError::StationAsset("GLB missing BIN chunk".into()))?;
    let json_str = std::str::from_utf8(json_bytes)
        .map_err(|e| SoilSimError::StationAsset(format!("GLB JSON not UTF-8: {e}")))?;
    let mut parser = JsonParser::new(json_str);
    let json = parser.parse_value()?;
    Ok(ParsedGlb { json, bin })
}

// --- Tiny recursive-descent JSON reader (just enough for glTF 2.0 metadata) ---

enum JsonVal {
    Null,
    Bool,
    Num(f64),
    Str,
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(arr) => Some(arr),
            _ => None,
        }
    }
    fn as_usize(&self) -> Option<usize> {
        match self {
            JsonVal::Num(n) if *n >= 0.0 && n.is_finite() => Some(*n as usize),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal, SoilSimError> {
        self.skip_ws();
        let Some(&b) = self.bytes.get(self.pos) else {
            return Err(SoilSimError::StationAsset("unexpected EOF in GLB JSON".into()));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(|_| JsonVal::Str),
            b't' => self.expect_lit(b"true", JsonVal::Bool),
            b'f' => self.expect_lit(b"false", JsonVal::Bool),
            b'n' => self.expect_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(SoilSimError::StationAsset(format!(
                "unexpected byte `{other}` in GLB JSON at {}",
                self.pos
            ))),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, SoilSimError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(SoilSimError::StationAsset("invalid literal in GLB JSON".into()))
        }
    }

    fn parse_string(&mut self) -> Result<String, SoilSimError> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(&esc) = self.bytes.get(self.pos) else {
                        return Err(SoilSimError::StationAsset("unterminated escape".into()));
                    };
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(SoilSimError::StationAsset("bad \\u escape".into()));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| SoilSimError::StationAsset("bad \\u utf8".into()))?;
                            self.pos += 4;
                            if let Ok(code) = u32::from_str_radix(hex, 16)
                                && let Some(ch) = char::from_u32(code)
                            {
                                out.push(ch);
                            }
                        }
                        _ => out.push(esc as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err(SoilSimError::StationAsset("unterminated string in GLB JSON".into()))
    }

    fn parse_number(&mut self) -> Result<JsonVal, SoilSimError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9' => self.pos += 1,
                _ => break,
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| SoilSimError::StationAsset("bad number utf8".into()))?;
        let n = s
            .parse::<f64>()
            .map_err(|e| SoilSimError::StationAsset(format!("bad JSON number `{s}`: {e}")))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_array(&mut self) -> Result<JsonVal, SoilSimError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(JsonVal::Arr(items));
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err(SoilSimError::StationAsset("expected `,` or `]` in GLB JSON".into())),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, SoilSimError> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(JsonVal::Obj(entries));
            }
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(SoilSimError::StationAsset("expected object key in GLB JSON".into()));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(SoilSimError::StationAsset("expected `:` in GLB JSON".into()));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err(SoilSimError::StationAsset("expected `,` or `}` in GLB JSON".into())),
            }
        }
    }
}
