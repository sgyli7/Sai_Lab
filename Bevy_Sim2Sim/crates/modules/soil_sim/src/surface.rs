//! `384x384` deformable layered terrain grid (`0.125 m` cell, `48 m x 48 m` yard),
//! `32x32` dirty-chunk bitset, Jolt 4-cell aligned dirty rects, real-time sculpting,
//! angle-of-repose soil flow, compaction, and chunk mesh generation.

use crate::error::SoilSimError;
use crate::materials::{
    BEDROCK_BEARING_PA, BEDROCK_DAMPING_PA_S_PER_M, BEDROCK_STIFFNESS_PA_PER_M, SoilMaterial,
    TOPSOIL_BEARING_PA, TOPSOIL_YIELD_PA,
};
use serde::{Deserialize, Serialize};

/// Heightfield grid resolution per side (`384 x 384`, non-PoT supported by Jolt P5).
pub const TERRAIN_GRID_SIZE: usize = 384;
/// Total cell count (`147_456`).
pub const TERRAIN_CELL_COUNT: usize = TERRAIN_GRID_SIZE * TERRAIN_GRID_SIZE;
/// Cell spacing in metres (aligned with `dirtTown` `CELL = 0.125`).
pub const TERRAIN_CELL_SIZE_M: f32 = 0.125;
/// Cell footprint area in `m^2`.
pub const TERRAIN_CELL_AREA_M2: f32 = TERRAIN_CELL_SIZE_M * TERRAIN_CELL_SIZE_M;
/// World yard span per side (`48.0 m`).
pub const TERRAIN_WORLD_SIZE_M: f32 = TERRAIN_GRID_SIZE as f32 * TERRAIN_CELL_SIZE_M;
/// World-space minimum X/Z coordinate corresponding to cell index `0`.
pub const TERRAIN_ORIGIN_M: f32 = -TERRAIN_WORLD_SIZE_M * 0.5;
/// Cells per render/sync chunk side (`32 x 32` cells).
pub const TERRAIN_CHUNK_CELLS: usize = 32;
/// Chunks per side (`384 / 32 = 12`).
pub const TERRAIN_CHUNKS_PER_SIDE: usize = TERRAIN_GRID_SIZE / TERRAIN_CHUNK_CELLS;
/// Total chunk count (`12 x 12 = 144`).
pub const TERRAIN_CHUNK_COUNT: usize = TERRAIN_CHUNKS_PER_SIDE * TERRAIN_CHUNKS_PER_SIDE;
/// Required Jolt `HeightFieldShape::SetHeights` block alignment (`4` samples).
pub const JOLT_HF_BLOCK_ALIGN: usize = 4;
/// Default thickness of the loose topsoil layer on a freshly initialized yard.
pub const DEFAULT_TOPSOIL_M: f32 = 0.20;
/// Default thickness of the subsoil layer on a freshly initialized yard.
pub const DEFAULT_SUBSOIL_M: f32 = 1.60;
/// Default base elevation offset so flat yard sits at `y = 0.0 m`.
pub const DEFAULT_BASE_M: f32 = -(DEFAULT_TOPSOIL_M + DEFAULT_SUBSOIL_M);

const FLOW_DIRS: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
];

/// Grid-aligned dirty rectangle `(x, z, w, h)` in cell indices, always
/// rounded out to multiples of [`JOLT_HF_BLOCK_ALIGN`] (`4`) for Jolt `SetHeights`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DirtyRect {
    pub x: usize,
    pub z: usize,
    pub w: usize,
    pub h: usize,
}

impl DirtyRect {
    /// Full `384x384` yard rectangle.
    pub const FULL: Self = Self {
        x: 0,
        z: 0,
        w: TERRAIN_GRID_SIZE,
        h: TERRAIN_GRID_SIZE,
    };

    /// Align an arbitrary exclusive cell range `[min_x, max_x_excl) x [min_z, max_z_excl)`
    /// outward to multiples of `4`, clamped strictly within `[0, TERRAIN_GRID_SIZE]`.
    pub fn align_to_jolt_block(
        min_x: usize,
        min_z: usize,
        max_x_excl: usize,
        max_z_excl: usize,
    ) -> Option<Self> {
        if min_x >= max_x_excl || min_z >= max_z_excl {
            return None;
        }
        let x0 = (min_x.min(TERRAIN_GRID_SIZE) / JOLT_HF_BLOCK_ALIGN) * JOLT_HF_BLOCK_ALIGN;
        let z0 = (min_z.min(TERRAIN_GRID_SIZE) / JOLT_HF_BLOCK_ALIGN) * JOLT_HF_BLOCK_ALIGN;
        let x1 = max_x_excl
            .min(TERRAIN_GRID_SIZE)
            .div_ceil(JOLT_HF_BLOCK_ALIGN)
            * JOLT_HF_BLOCK_ALIGN;
        let z1 = max_z_excl
            .min(TERRAIN_GRID_SIZE)
            .div_ceil(JOLT_HF_BLOCK_ALIGN)
            * JOLT_HF_BLOCK_ALIGN;
        let x1 = x1.min(TERRAIN_GRID_SIZE);
        let z1 = z1.min(TERRAIN_GRID_SIZE);
        if x1 <= x0 || z1 <= z0 {
            return None;
        }
        Some(Self {
            x: x0,
            z: z0,
            w: x1 - x0,
            h: z1 - z0,
        })
    }

    pub const fn is_aligned_4(&self) -> bool {
        self.x % JOLT_HF_BLOCK_ALIGN == 0
            && self.z % JOLT_HF_BLOCK_ALIGN == 0
            && self.w % JOLT_HF_BLOCK_ALIGN == 0
            && self.h % JOLT_HF_BLOCK_ALIGN == 0
    }

    pub const fn is_in_bounds(&self) -> bool {
        self.w > 0
            && self.h > 0
            && self.x + self.w <= TERRAIN_GRID_SIZE
            && self.z + self.h <= TERRAIN_GRID_SIZE
    }

    /// Merge two dirty rects into their minimal aligned bounding rect.
    pub fn union(self, other: Self) -> Self {
        let x0 = self.x.min(other.x);
        let z0 = self.z.min(other.z);
        let x1 = (self.x + self.w).max(other.x + other.w);
        let z1 = (self.z + self.h).max(other.z + other.h);
        Self::align_to_jolt_block(x0, z0, x1, z1).unwrap_or(self)
    }
}

/// Compact fixed-size bitset tracking dirty `32x32` chunks (`12 x 12 = 144` bits).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirtyChunkBitset {
    words: [u64; 3],
}

impl DirtyChunkBitset {
    pub const fn empty() -> Self {
        Self { words: [0; 3] }
    }

    pub fn full() -> Self {
        let mut s = Self::empty();
        for idx in 0..TERRAIN_CHUNK_COUNT {
            s.set_idx(idx);
        }
        s
    }

    #[inline]
    fn set_idx(&mut self, idx: usize) {
        if idx < TERRAIN_CHUNK_COUNT {
            self.words[idx / 64] |= 1_u64 << (idx % 64);
        }
    }

    #[inline]
    pub fn mark_chunk(&mut self, chunk_x: usize, chunk_z: usize) {
        if chunk_x < TERRAIN_CHUNKS_PER_SIDE && chunk_z < TERRAIN_CHUNKS_PER_SIDE {
            self.set_idx(chunk_z * TERRAIN_CHUNKS_PER_SIDE + chunk_x);
        }
    }

    #[inline]
    pub fn mark_cell(&mut self, x: usize, z: usize) {
        if x >= TERRAIN_GRID_SIZE || z >= TERRAIN_GRID_SIZE {
            return;
        }
        let cx = x / TERRAIN_CHUNK_CELLS;
        let cz = z / TERRAIN_CHUNK_CELLS;
        self.mark_chunk(cx, cz);
        // Vertex seam AND 1-cell central-difference normal halo belong to adjacent chunks.
        let lx = x % TERRAIN_CHUNK_CELLS;
        let lz = z % TERRAIN_CHUNK_CELLS;
        let prev_x = lx <= 1 && cx > 0;
        let prev_z = lz <= 1 && cz > 0;
        let next_x = lx == TERRAIN_CHUNK_CELLS - 1 && cx + 1 < TERRAIN_CHUNKS_PER_SIDE;
        let next_z = lz == TERRAIN_CHUNK_CELLS - 1 && cz + 1 < TERRAIN_CHUNKS_PER_SIDE;
        if prev_x {
            self.mark_chunk(cx - 1, cz);
        }
        if prev_z {
            self.mark_chunk(cx, cz - 1);
        }
        if next_x {
            self.mark_chunk(cx + 1, cz);
        }
        if next_z {
            self.mark_chunk(cx, cz + 1);
        }
        if prev_x && prev_z {
            self.mark_chunk(cx - 1, cz - 1);
        }
        if next_x && prev_z {
            self.mark_chunk(cx + 1, cz - 1);
        }
        if prev_x && next_z {
            self.mark_chunk(cx - 1, cz + 1);
        }
        if next_x && next_z {
            self.mark_chunk(cx + 1, cz + 1);
        }
    }

    pub fn mark_rect(&mut self, rect: DirtyRect) {
        if rect.w == 0 || rect.h == 0 {
            return;
        }
        let x0 = rect.x.saturating_sub(1).min(TERRAIN_GRID_SIZE.saturating_sub(1));
        let z0 = rect.z.saturating_sub(1).min(TERRAIN_GRID_SIZE.saturating_sub(1));
        let x1 = (rect.x + rect.w).min(TERRAIN_GRID_SIZE - 1);
        let z1 = (rect.z + rect.h).min(TERRAIN_GRID_SIZE - 1);
        let cx0 = (x0 / TERRAIN_CHUNK_CELLS).saturating_sub(usize::from(x0 % TERRAIN_CHUNK_CELLS == 0));
        let cz0 = (z0 / TERRAIN_CHUNK_CELLS).saturating_sub(usize::from(z0 % TERRAIN_CHUNK_CELLS == 0));
        let cx1 = x1 / TERRAIN_CHUNK_CELLS;
        let cz1 = z1 / TERRAIN_CHUNK_CELLS;
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                self.mark_chunk(cx, cz);
            }
        }
    }

    #[inline]
    pub fn is_dirty(&self, chunk_x: usize, chunk_z: usize) -> bool {
        if chunk_x >= TERRAIN_CHUNKS_PER_SIDE || chunk_z >= TERRAIN_CHUNKS_PER_SIDE {
            return false;
        }
        let idx = chunk_z * TERRAIN_CHUNKS_PER_SIDE + chunk_x;
        (self.words[idx / 64] & (1_u64 << (idx % 64))) != 0
    }

    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.words == [0; 3]
    }

    pub fn clear(&mut self) {
        self.words = [0; 3];
    }

    pub fn iter_dirty(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..TERRAIN_CHUNK_COUNT).filter_map(|idx| {
            let bit = (self.words[idx / 64] >> (idx % 64)) & 1;
            if bit != 0 {
                Some((idx % TERRAIN_CHUNKS_PER_SIDE, idx / TERRAIN_CHUNKS_PER_SIDE))
            } else {
                None
            }
        })
    }

    pub fn drain_dirty(&mut self) -> Vec<(usize, usize)> {
        let out: Vec<_> = self.iter_dirty().collect();
        self.clear();
        out
    }
}

/// Stratified soil column stored at every cell of [`TerrainSurface`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SoilColumn {
    /// Loose/organic upper soil depth (m, `>= 0`).
    pub topsoil_m: f32,
    /// Deeper consolidated soil depth (m, `>= 0`).
    pub subsoil_m: f32,
    /// Non-erodible bedrock elevation (m). Surface height is `base_m + subsoil_m + topsoil_m`.
    pub base_m: f32,
    pub topsoil_mat: SoilMaterial,
    pub subsoil_mat: SoilMaterial,
    /// Intact turf/grass coverage in `[0, 1]`.
    pub grass_01: f32,
    /// Tire/foot tread imprint intensity in `[0, 1]`.
    pub tread_01: f32,
    /// Irreversible compaction state in `[0, 1]`.
    pub compaction_01: f32,
    /// Moisture saturation in `[0, 1]`.
    pub wetness_01: f32,
}

impl SoilColumn {
    pub fn new(
        topsoil_m: f32,
        subsoil_m: f32,
        base_m: f32,
        mat: SoilMaterial,
        grass_01: f32,
        compaction_01: f32,
    ) -> Self {
        Self {
            topsoil_m: topsoil_m.max(0.0),
            subsoil_m: subsoil_m.max(0.0),
            base_m,
            topsoil_mat: mat,
            subsoil_mat: mat,
            grass_01: grass_01.clamp(0.0, 1.0),
            tread_01: 0.0,
            compaction_01: compaction_01.clamp(0.0, 1.0),
            wetness_01: 0.12,
        }
    }

    #[inline]
    pub fn height_m(&self) -> f32 {
        self.base_m + self.subsoil_m + self.topsoil_m
    }

    #[inline]
    pub fn removable_depth_m(&self) -> f32 {
        self.topsoil_m + self.subsoil_m
    }

    #[inline]
    pub fn effective_surface_material(&self) -> SoilMaterial {
        if self.topsoil_m > 1e-4 {
            self.topsoil_mat
        } else {
            self.subsoil_mat
        }
    }

    /// Bearing capacity `p_max` (Pa) accounting for turf/bedrock fallback,
    /// compaction, and wetness.
    pub fn effective_bearing_pa(&self) -> f32 {
        if self.removable_depth_m() <= 1e-4 {
            return BEDROCK_BEARING_PA;
        }
        let spec = self.effective_surface_material().spec();
        let base_cap = spec.bearing_capacity_pa(self.compaction_01, self.wetness_01);
        if self.grass_01 > 0.05 && self.topsoil_m > 0.01 {
            let turf = TOPSOIL_BEARING_PA * (0.28 + 0.72 * self.compaction_01)
                * (1.0 - 0.47 * self.wetness_01);
            base_cap.max(turf * 0.9 + base_cap * 0.1)
        } else {
            base_cap
        }
    }

    /// Continuum vertical stiffness (`Pa/m`) for Jolt soft-soil contact.
    pub fn effective_stiffness_pa_per_m(&self) -> f32 {
        if self.removable_depth_m() <= 1e-4 {
            return BEDROCK_STIFFNESS_PA_PER_M;
        }
        self.effective_surface_material()
            .spec()
            .effective_stiffness_pa_per_m(self.compaction_01, self.wetness_01)
    }

    /// Continuum vertical damping (`Pa*s/m`) for Jolt soft-soil contact.
    pub fn effective_damping_pa_s_per_m(&self) -> f32 {
        if self.removable_depth_m() <= 1e-4 {
            return BEDROCK_DAMPING_PA_S_PER_M;
        }
        self.effective_surface_material()
            .spec()
            .effective_damping_pa_s_per_m(self.compaction_01, self.wetness_01)
    }

    /// Shear/cut yield pressure (Pa).
    pub fn effective_cut_threshold_pa(&self) -> f32 {
        if self.removable_depth_m() <= 1e-4 {
            return BEDROCK_BEARING_PA;
        }
        let mat_cut = self
            .effective_surface_material()
            .spec()
            .cut_resistance_pa(self.compaction_01, self.wetness_01);
        if self.grass_01 > 0.05 && self.topsoil_m > 0.01 {
            mat_cut.max(TOPSOIL_YIELD_PA * (0.5 + 0.5 * self.grass_01))
        } else {
            mat_cut
        }
    }

    /// Excavate up to `depth_m` from topsoil first, then subsoil (never below `base_m`).
    /// Returns `(actual_removed_m, removed_surface_material)`.
    pub fn take_depth(&mut self, depth_m: f32) -> (f32, SoilMaterial) {
        if depth_m <= 0.0 || self.removable_depth_m() <= 0.0 {
            return (0.0, self.effective_surface_material());
        }
        let mat = self.effective_surface_material();
        let take_top = depth_m.min(self.topsoil_m);
        self.topsoil_m -= take_top;
        let rem = (depth_m - take_top).max(0.0);
        let take_sub = rem.min(self.subsoil_m);
        self.subsoil_m -= take_sub;
        let removed = take_top + take_sub;
        if removed > 1e-6 {
            let grass_loss = (removed / 0.04).clamp(0.0, 1.0);
            self.grass_01 = (self.grass_01 - grass_loss).max(0.0);
            self.tread_01 = 0.0;
        }
        (removed, mat)
    }

    /// Deposit `depth_m` of loose material onto the top of the column.
    pub fn add_depth(&mut self, depth_m: f32, mat: SoilMaterial) {
        if depth_m <= 0.0 {
            return;
        }
        let old_top = self.topsoil_m;
        let new_top = old_top + depth_m;
        if old_top <= 1e-5 || depth_m >= 0.005 || depth_m >= old_top * 0.25 {
            self.topsoil_mat = mat;
        }
        // Loose freshly deposited soil reduces effective surface compaction proportionally.
        let blend = (depth_m / new_top.max(0.02)).clamp(0.0, 1.0);
        self.compaction_01 = (self.compaction_01 * (1.0 - blend) + 0.12 * blend).clamp(0.0, 1.0);
        self.topsoil_m = new_top;
        self.grass_01 = 0.0;
        self.tread_01 = 0.0;
    }

    /// Apply irreversible compaction & tread imprint from surface contact pressure (Pa).
    /// Returns `true` if compaction or tread changed meaningfully.
    pub fn apply_pressure(&mut self, pressure_pa: f32, dt: f32) -> bool {
        if pressure_pa < 1_000.0 || dt <= 0.0 {
            return false;
        }
        let mut changed = false;
        let tread_target = (pressure_pa / 31_000.0).clamp(0.0, 1.0);
        if tread_target > self.tread_01 + 0.002 {
            self.tread_01 = tread_target;
            changed = true;
        }
        let spec = self.effective_surface_material().spec();
        let target_pack = (pressure_pa / spec.pack_at_pa * (1.0 + 0.30 * self.wetness_01))
            .clamp(0.0, 1.0);
        let add = (target_pack - self.compaction_01).max(0.0) * (1.0 - (-dt * 6.0).exp());
        if add > 1e-5 {
            self.compaction_01 = (self.compaction_01 + add).min(1.0);
            changed = true;
        }
        changed
    }
}

/// Packed per-cell soft-ground contact arrays matching `SaiJoltSoilGridDesc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoilGridParams {
    pub origin_x: f64,
    pub origin_z: f64,
    pub cell_size: f32,
    pub cells_x: u32,
    pub cells_z: u32,
    pub max_pressure_pa: Vec<f32>,
    pub stiffness_pa_per_m: Vec<f32>,
    pub damping_pa_s_per_m: Vec<f32>,
    pub default_max_pressure_pa: f32,
    pub default_stiffness_pa_per_m: f32,
    pub default_damping_pa_s_per_m: f32,
    pub default_footprint_area_m2: f32,
}

/// Render mesh data for a single `32x32` terrain chunk (`33x33` vertices for exact seams).
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainChunkMesh {
    pub chunk_x: usize,
    pub chunk_z: usize,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

/// Summary of one [`TerrainSurface::step_soil_flow_and_compaction`] call.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SoilFlowReport {
    pub dirty_rects: Vec<DirtyRect>,
    pub moved_volume_m3: f64,
    pub active_cells: usize,
    pub compacted_cells: usize,
}

/// Primary `384x384` deformable soil surface owning layered columns, elevation
/// cache, dirty-chunk tracking, sculpting operations, and angle-of-repose flow.
#[derive(Debug, Clone)]
pub struct TerrainSurface {
    cols: Vec<SoilColumn>,
    heights: Vec<f32>,
    dirty_chunks: DirtyChunkBitset,
    slip_speed: Vec<[f32; 8]>,
    active_flow: Vec<usize>,
    queued_flow: Vec<bool>,
    pending_pressure_pa: Vec<f32>,
    loaded_cells: Vec<usize>,
    queued_load: Vec<bool>,
    default_material: SoilMaterial,
    revision: u64,
}

impl TerrainSurface {
    /// Create a perfectly flat yard at `y = 0.0 m`.
    pub fn new_flat(default_material: SoilMaterial) -> Self {
        let col = SoilColumn::new(
            DEFAULT_TOPSOIL_M,
            DEFAULT_SUBSOIL_M,
            DEFAULT_BASE_M,
            default_material,
            0.85,
            0.78,
        );
        let cols = vec![col; TERRAIN_CELL_COUNT];
        let heights = vec![col.height_m(); TERRAIN_CELL_COUNT];
        Self {
            cols,
            heights,
            dirty_chunks: DirtyChunkBitset::full(),
            slip_speed: vec![[0.0; 8]; TERRAIN_CELL_COUNT],
            active_flow: Vec::new(),
            queued_flow: vec![false; TERRAIN_CELL_COUNT],
            pending_pressure_pa: vec![0.0; TERRAIN_CELL_COUNT],
            loaded_cells: Vec::new(),
            queued_load: vec![false; TERRAIN_CELL_COUNT],
            default_material,
            revision: 1,
        }
    }

    /// Create a playground yard with a flat central Goose staging pad (`|x|, |z| < 8 m`)
    /// framed by gentle outer earth berms and soil mounds.
    pub fn new_playground_yard(default_material: SoilMaterial) -> Self {
        let mut s = Self::new_flat(default_material);
        let bell = |u: f32| (-u * u).exp();
        for z in 0..TERRAIN_GRID_SIZE {
            for x in 0..TERRAIN_GRID_SIZE {
                let [wx, wz] = Self::cell_center_xz(x, z);
                let mound = |cx: f32, cz: f32, r: f32, h: f32| -> f32 {
                    let d = ((wx - cx).powi(2) + (wz - cz).powi(2) * 1.35).sqrt();
                    h * (1.0 - (d / r).powf(1.38)).max(0.0)
                };
                let back = mound(-11.0, -13.0, 4.8, 1.35) + mound(10.5, -14.0, 4.2, 1.10);
                let berm = 0.55 * bell((wz + 16.5 + 0.15 * wx.sin()) / 2.2) * bell((wx / 8.0).powi(2));
                let rim = 0.65 * bell((wx.abs() - 18.0) / 2.6) * bell(wz / 16.0);
                let h = back + berm + rim;
                if h > 1e-4 {
                    let idx = Self::cell_index(x, z);
                    s.cols[idx].topsoil_m += h;
                    s.heights[idx] = s.cols[idx].height_m();
                }
            }
        }
        // Place distinct sand and gravel test strips outside the central staging pad.
        let _ = s.paint_material_rect(-16.0, -8.0, 6.0, 12.0, SoilMaterial::Sand);
        let _ = s.paint_material_rect(10.0, -8.0, 6.0, 12.0, SoilMaterial::Gravel);
        s.dirty_chunks = DirtyChunkBitset::full();
        s.revision = 1;
        s
    }

    /// Reset the yard back to a flat baseline, returning the full aligned dirty rect.
    pub fn reset_yard(&mut self, default_material: SoilMaterial) -> DirtyRect {
        *self = Self::new_flat(default_material);
        DirtyRect::FULL
    }

    #[inline]
    pub const fn cell_index(x: usize, z: usize) -> usize {
        z * TERRAIN_GRID_SIZE + x
    }

    #[inline]
    pub fn cell_center_xz(x: usize, z: usize) -> [f32; 2] {
        [
            TERRAIN_ORIGIN_M + (x as f32 + 0.5) * TERRAIN_CELL_SIZE_M,
            TERRAIN_ORIGIN_M + (z as f32 + 0.5) * TERRAIN_CELL_SIZE_M,
        ]
    }

    #[inline]
    pub fn world_to_cell(wx: f32, wz: f32) -> (usize, usize) {
        let ix = ((wx - TERRAIN_ORIGIN_M) / TERRAIN_CELL_SIZE_M)
            .clamp(0.0, (TERRAIN_GRID_SIZE - 1) as f32) as usize;
        let iz = ((wz - TERRAIN_ORIGIN_M) / TERRAIN_CELL_SIZE_M)
            .clamp(0.0, (TERRAIN_GRID_SIZE - 1) as f32) as usize;
        (ix, iz)
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn default_material(&self) -> SoilMaterial {
        self.default_material
    }

    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    pub fn columns(&self) -> &[SoilColumn] {
        &self.cols
    }

    pub fn dirty_chunks(&self) -> &DirtyChunkBitset {
        &self.dirty_chunks
    }

    pub fn dirty_chunks_mut(&mut self) -> &mut DirtyChunkBitset {
        &mut self.dirty_chunks
    }

    #[inline]
    pub fn column(&self, x: usize, z: usize) -> &SoilColumn {
        &self.cols[Self::cell_index(x, z)]
    }

    #[inline]
    pub fn height_cell(&self, x: usize, z: usize) -> f32 {
        self.heights[Self::cell_index(x, z)]
    }

    /// Bilinear terrain height sample (m) at world `(wx, wz)`.
    pub fn sample_height_at(&self, wx: f32, wz: f32) -> f32 {
        let fx = ((wx - TERRAIN_ORIGIN_M) / TERRAIN_CELL_SIZE_M - 0.5)
            .clamp(0.0, (TERRAIN_GRID_SIZE - 1) as f32);
        let fz = ((wz - TERRAIN_ORIGIN_M) / TERRAIN_CELL_SIZE_M - 0.5)
            .clamp(0.0, (TERRAIN_GRID_SIZE - 1) as f32);
        let x0 = fx.floor() as usize;
        let z0 = fz.floor() as usize;
        let x1 = (x0 + 1).min(TERRAIN_GRID_SIZE - 1);
        let z1 = (z0 + 1).min(TERRAIN_GRID_SIZE - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let h00 = self.height_cell(x0, z0);
        let h10 = self.height_cell(x1, z0);
        let h01 = self.height_cell(x0, z1);
        let h11 = self.height_cell(x1, z1);
        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * tz
    }

    /// Central-difference unit surface normal (Y-up) at cell `(x, z)`.
    pub fn cell_normal(&self, x: usize, z: usize) -> [f32; 3] {
        let xl = x.saturating_sub(1);
        let xr = (x + 1).min(TERRAIN_GRID_SIZE - 1);
        let zd = z.saturating_sub(1);
        let zu = (z + 1).min(TERRAIN_GRID_SIZE - 1);
        let dx_m = (xr - xl).max(1) as f32 * TERRAIN_CELL_SIZE_M;
        let dz_m = (zu - zd).max(1) as f32 * TERRAIN_CELL_SIZE_M;
        let dhdx = (self.height_cell(xr, z) - self.height_cell(xl, z)) / dx_m;
        let dhdz = (self.height_cell(x, zu) - self.height_cell(x, zd)) / dz_m;
        let nx = -dhdx;
        let ny = 1.0_f32;
        let nz = -dhdz;
        let inv = (nx * nx + ny * ny + nz * nz).sqrt().recip();
        [nx * inv, ny * inv, nz * inv]
    }

    pub fn sample_normal_at(&self, wx: f32, wz: f32) -> [f32; 3] {
        let (x, z) = Self::world_to_cell(wx, wz);
        self.cell_normal(x, z)
    }

    pub fn sample_material_at(&self, wx: f32, wz: f32) -> SoilMaterial {
        let (x, z) = Self::world_to_cell(wx, wz);
        self.column(x, z).effective_surface_material()
    }

    /// Total removable soil volume (`m^3`) across the entire grid for conservation checks.
    pub fn total_soil_volume_m3(&self) -> f64 {
        let sum_h: f64 = self
            .cols
            .iter()
            .map(|c| f64::from(c.topsoil_m) + f64::from(c.subsoil_m))
            .sum();
        sum_h * f64::from(TERRAIN_CELL_AREA_M2)
    }

    /// Extract row-major heights (`w * h`) matching Jolt `HeightFieldShape::SetHeights`.
    pub fn extract_height_subrect(&self, rect: DirtyRect) -> Result<Vec<f32>, SoilSimError> {
        if !rect.is_in_bounds() {
            return Err(SoilSimError::RectOutOfBounds {
                x: rect.x,
                z: rect.z,
                w: rect.w,
                h: rect.h,
                grid_size: TERRAIN_GRID_SIZE,
            });
        }
        let mut out = Vec::with_capacity(rect.w * rect.h);
        for z in rect.z..(rect.z + rect.h) {
            let start = z * TERRAIN_GRID_SIZE + rect.x;
            out.extend_from_slice(&self.heights[start..(start + rect.w)]);
        }
        Ok(out)
    }

    /// Pack per-cell soft-ground contact arrays aligned with `SaiJoltSoilGridDesc`.
    pub fn pack_soil_grid_params(&self) -> SoilGridParams {
        let def = self.default_material.spec();
        let mut max_pressure_pa = Vec::with_capacity(TERRAIN_CELL_COUNT);
        let mut stiffness_pa_per_m = Vec::with_capacity(TERRAIN_CELL_COUNT);
        let mut damping_pa_s_per_m = Vec::with_capacity(TERRAIN_CELL_COUNT);
        for col in &self.cols {
            max_pressure_pa.push(col.effective_bearing_pa());
            stiffness_pa_per_m.push(col.effective_stiffness_pa_per_m());
            damping_pa_s_per_m.push(col.effective_damping_pa_s_per_m());
        }
        SoilGridParams {
            origin_x: f64::from(TERRAIN_ORIGIN_M),
            origin_z: f64::from(TERRAIN_ORIGIN_M),
            cell_size: TERRAIN_CELL_SIZE_M,
            cells_x: TERRAIN_GRID_SIZE as u32,
            cells_z: TERRAIN_GRID_SIZE as u32,
            max_pressure_pa,
            stiffness_pa_per_m,
            damping_pa_s_per_m,
            default_max_pressure_pa: def.bearing_p_max_pa,
            default_stiffness_pa_per_m: def.stiffness_pa_per_m,
            default_damping_pa_s_per_m: def.damping_pa_s_per_m,
            default_footprint_area_m2: TERRAIN_CELL_AREA_M2,
        }
    }

    /// Update only a sub-rect inside an existing [`SoilGridParams`] buffer.
    pub fn update_soil_grid_params_rect(
        &self,
        rect: DirtyRect,
        out: &mut SoilGridParams,
    ) -> Result<(), SoilSimError> {
        if !rect.is_in_bounds() {
            return Err(SoilSimError::RectOutOfBounds {
                x: rect.x,
                z: rect.z,
                w: rect.w,
                h: rect.h,
                grid_size: TERRAIN_GRID_SIZE,
            });
        }
        for z in rect.z..(rect.z + rect.h) {
            let row = z * TERRAIN_GRID_SIZE;
            for x in rect.x..(rect.x + rect.w) {
                let idx = row + x;
                let col = &self.cols[idx];
                out.max_pressure_pa[idx] = col.effective_bearing_pa();
                out.stiffness_pa_per_m[idx] = col.effective_stiffness_pa_per_m();
                out.damping_pa_s_per_m[idx] = col.effective_damping_pa_s_per_m();
            }
        }
        Ok(())
    }

    /// Paint a rectangular region's surface material without changing elevation.
    pub fn paint_material_rect(
        &mut self,
        min_x: f32,
        min_z: f32,
        width_m: f32,
        length_m: f32,
        mat: SoilMaterial,
    ) -> Option<DirtyRect> {
        if width_m <= 0.0 || length_m <= 0.0 {
            return None;
        }
        let (x0, z0) = Self::world_to_cell(min_x, min_z);
        let (x1, z1) = Self::world_to_cell(min_x + width_m, min_z + length_m);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let col = &mut self.cols[Self::cell_index(x, z)];
                col.topsoil_mat = mat;
                col.subsoil_mat = mat;
                col.grass_01 = 0.0;
            }
        }
        let rect = DirtyRect::align_to_jolt_block(x0, z0, x1 + 1, z1 + 1)?;
        self.dirty_chunks.mark_rect(rect);
        self.revision += 1;
        Some(rect)
    }

    /// Sculpt a smooth cosine crater centered at `(center_x, center_z)`.
    /// Returns the 4-cell Jolt-aligned dirty rect if any cells changed.
    pub fn sculpt_crater(
        &mut self,
        center_x: f32,
        center_z: f32,
        radius_m: f32,
        depth_m: f32,
    ) -> Option<DirtyRect> {
        if !center_x.is_finite()
            || !center_z.is_finite()
            || !radius_m.is_finite()
            || !depth_m.is_finite()
            || radius_m <= 0.0
            || depth_m <= 0.0
        {
            return None;
        }
        let (x0, z0) = Self::world_to_cell(center_x - radius_m, center_z - radius_m);
        let (x1, z1) = Self::world_to_cell(center_x + radius_m, center_z + radius_m);
        let mut changed = false;
        let (mut cx0, mut cz0, mut cx1, mut cz1) = (TERRAIN_GRID_SIZE, TERRAIN_GRID_SIZE, 0, 0);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let [wx, wz] = Self::cell_center_xz(x, z);
                let dist = (wx - center_x).hypot(wz - center_z);
                if dist >= radius_m {
                    continue;
                }
                let t = dist / radius_m;
                let profile = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                let cut = depth_m * profile;
                let idx = Self::cell_index(x, z);
                let (removed, _) = self.cols[idx].take_depth(cut);
                if removed > 1e-6 {
                    self.heights[idx] = self.cols[idx].height_m();
                    self.enqueue_flow_neighborhood(x, z);
                    cx0 = cx0.min(x);
                    cz0 = cz0.min(z);
                    cx1 = cx1.max(x + 1);
                    cz1 = cz1.max(z + 1);
                    changed = true;
                }
            }
        }
        if !changed {
            return None;
        }
        let rect = DirtyRect::align_to_jolt_block(cx0, cz0, cx1, cz1)?;
        self.dirty_chunks.mark_rect(rect);
        self.revision += 1;
        Some(rect)
    }

    /// Deposit a smooth cosine soil pile centered at `(center_x, center_z)`.
    pub fn deposit_pile(
        &mut self,
        center_x: f32,
        center_z: f32,
        radius_m: f32,
        height_m: f32,
        mat: SoilMaterial,
    ) -> Option<DirtyRect> {
        if !center_x.is_finite()
            || !center_z.is_finite()
            || !radius_m.is_finite()
            || !height_m.is_finite()
            || radius_m <= 0.0
            || height_m <= 0.0
        {
            return None;
        }
        let (x0, z0) = Self::world_to_cell(center_x - radius_m, center_z - radius_m);
        let (x1, z1) = Self::world_to_cell(center_x + radius_m, center_z + radius_m);
        let mut changed = false;
        let (mut cx0, mut cz0, mut cx1, mut cz1) = (TERRAIN_GRID_SIZE, TERRAIN_GRID_SIZE, 0, 0);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let [wx, wz] = Self::cell_center_xz(x, z);
                let dist = (wx - center_x).hypot(wz - center_z);
                if dist >= radius_m {
                    continue;
                }
                let t = dist / radius_m;
                let profile = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                let add = height_m * profile;
                if add > 1e-6 {
                    let idx = Self::cell_index(x, z);
                    self.cols[idx].add_depth(add, mat);
                    self.heights[idx] = self.cols[idx].height_m();
                    self.enqueue_flow_neighborhood(x, z);
                    cx0 = cx0.min(x);
                    cz0 = cz0.min(z);
                    cx1 = cx1.max(x + 1);
                    cz1 = cz1.max(z + 1);
                    changed = true;
                }
            }
        }
        if !changed {
            return None;
        }
        let rect = DirtyRect::align_to_jolt_block(cx0, cz0, cx1, cz1)?;
        self.dirty_chunks.mark_rect(rect);
        self.revision += 1;
        Some(rect)
    }

    /// Sculpt a linear ramp rising from `0` at `(start_x, start_z)` to `height_delta_m`
    /// at `(end_x, end_z)` across `width_m` with feathered lateral shoulders.
    #[allow(clippy::too_many_arguments)]
    pub fn sculpt_ramp(
        &mut self,
        start_x: f32,
        start_z: f32,
        end_x: f32,
        end_z: f32,
        width_m: f32,
        height_delta_m: f32,
        mat: SoilMaterial,
    ) -> Option<DirtyRect> {
        let dx = end_x - start_x;
        let dz = end_z - start_z;
        let len = dx.hypot(dz);
        if !len.is_finite()
            || !width_m.is_finite()
            || !height_delta_m.is_finite()
            || len < 1e-4
            || width_m <= 0.0
            || height_delta_m.abs() < 1e-6
        {
            return None;
        }
        let (ux, uz) = (dx / len, dz / len);
        let half_w = width_m * 0.5;
        let margin = half_w + TERRAIN_CELL_SIZE_M;
        let min_x = start_x.min(end_x) - margin;
        let max_x = start_x.max(end_x) + margin;
        let min_z = start_z.min(end_z) - margin;
        let max_z = start_z.max(end_z) + margin;
        let (x0, z0) = Self::world_to_cell(min_x, min_z);
        let (x1, z1) = Self::world_to_cell(max_x, max_z);

        let mut changed = false;
        let (mut cx0, mut cz0, mut cx1, mut cz1) = (TERRAIN_GRID_SIZE, TERRAIN_GRID_SIZE, 0, 0);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let [wx, wz] = Self::cell_center_xz(x, z);
                let rx = wx - start_x;
                let rz = wz - start_z;
                let along = rx * ux + rz * uz;
                let across = (-rx * uz + rz * ux).abs();
                if !(0.0..=len).contains(&along) || across > half_w {
                    continue;
                }
                let lat = if across <= half_w * 0.8 {
                    1.0
                } else {
                    let u = ((across - half_w * 0.8) / (half_w * 0.2)).clamp(0.0, 1.0);
                    0.5 * (1.0 + (std::f32::consts::PI * u).cos())
                };
                let delta = height_delta_m * (along / len) * lat;
                let idx = Self::cell_index(x, z);
                if delta > 0.0 {
                    self.cols[idx].add_depth(delta, mat);
                    self.cols[idx].compaction_01 = 0.72;
                } else {
                    self.cols[idx].take_depth(-delta);
                }
                self.heights[idx] = self.cols[idx].height_m();
                self.enqueue_flow_neighborhood(x, z);
                cx0 = cx0.min(x);
                cz0 = cz0.min(z);
                cx1 = cx1.max(x + 1);
                cz1 = cz1.max(z + 1);
                changed = true;
            }
        }
        if !changed {
            return None;
        }
        let rect = DirtyRect::align_to_jolt_block(cx0, cz0, cx1, cz1)?;
        self.dirty_chunks.mark_rect(rect);
        self.revision += 1;
        Some(rect)
    }

    /// Sculpt a beveled trench along the segment from `(start_x, start_z)` to `(end_x, end_z)`.
    pub fn sculpt_trench(
        &mut self,
        start_x: f32,
        start_z: f32,
        end_x: f32,
        end_z: f32,
        width_m: f32,
        depth_m: f32,
    ) -> Option<DirtyRect> {
        let dx = end_x - start_x;
        let dz = end_z - start_z;
        let len_sq = dx * dx + dz * dz;
        if !width_m.is_finite()
            || !depth_m.is_finite()
            || width_m <= 0.0
            || depth_m <= 0.0
            || len_sq < 1e-8
        {
            return None;
        }
        let half_w = width_m * 0.5;
        let margin = half_w + TERRAIN_CELL_SIZE_M;
        let (x0, z0) = Self::world_to_cell(start_x.min(end_x) - margin, start_z.min(end_z) - margin);
        let (x1, z1) = Self::world_to_cell(start_x.max(end_x) + margin, start_z.max(end_z) + margin);
        let mut changed = false;
        let (mut cx0, mut cz0, mut cx1, mut cz1) = (TERRAIN_GRID_SIZE, TERRAIN_GRID_SIZE, 0, 0);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let [wx, wz] = Self::cell_center_xz(x, z);
                let t = (((wx - start_x) * dx + (wz - start_z) * dz) / len_sq).clamp(0.0, 1.0);
                let px = start_x + dx * t;
                let pz = start_z + dz * t;
                let dist = (wx - px).hypot(wz - pz);
                if dist >= half_w {
                    continue;
                }
                let u = dist / half_w;
                let profile = if u <= 0.55 {
                    1.0
                } else {
                    let s = ((u - 0.55) / 0.45).clamp(0.0, 1.0);
                    0.5 * (1.0 + (std::f32::consts::PI * s).cos())
                };
                let idx = Self::cell_index(x, z);
                let (removed, _) = self.cols[idx].take_depth(depth_m * profile);
                if removed > 1e-6 {
                    self.heights[idx] = self.cols[idx].height_m();
                    self.enqueue_flow_neighborhood(x, z);
                    cx0 = cx0.min(x);
                    cz0 = cz0.min(z);
                    cx1 = cx1.max(x + 1);
                    cz1 = cz1.max(z + 1);
                    changed = true;
                }
            }
        }
        if !changed {
            return None;
        }
        let rect = DirtyRect::align_to_jolt_block(cx0, cz0, cx1, cz1)?;
        self.dirty_chunks.mark_rect(rect);
        self.revision += 1;
        Some(rect)
    }

    /// Stamp an oriented rectangular tire/foot imprint applying tread, compaction,
    /// and plastic sinkage (clamped softly by material bearing capacity).
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_footprint(
        &mut self,
        center_x: f32,
        center_z: f32,
        length_m: f32,
        width_m: f32,
        yaw_rad: f32,
        pressure_pa: f32,
        sink_m: f32,
    ) -> Option<DirtyRect> {
        if !center_x.is_finite()
            || !center_z.is_finite()
            || !length_m.is_finite()
            || !width_m.is_finite()
            || !pressure_pa.is_finite()
            || length_m <= 0.0
            || width_m <= 0.0
        {
            return None;
        }
        let hl = length_m * 0.5;
        let hw = width_m * 0.5;
        let r = hl.hypot(hw) + TERRAIN_CELL_SIZE_M;
        let (x0, z0) = Self::world_to_cell(center_x - r, center_z - r);
        let (x1, z1) = Self::world_to_cell(center_x + r, center_z + r);
        let (sy, cy) = yaw_rad.sin_cos();

        let mut changed = false;
        let (mut cx0, mut cz0, mut cx1, mut cz1) = (TERRAIN_GRID_SIZE, TERRAIN_GRID_SIZE, 0, 0);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let [wx, wz] = Self::cell_center_xz(x, z);
                let rx = wx - center_x;
                let rz = wz - center_z;
                let local_l = rx * cy + rz * sy;
                let local_w = -rx * sy + rz * cy;
                if local_l.abs() > hl || local_w.abs() > hw {
                    continue;
                }
                let idx = Self::cell_index(x, z);
                let col = &mut self.cols[idx];
                let mut cell_changed = false;
                if sink_m > 0.0 {
                    let cap = col.effective_bearing_pa().max(1.0);
                    let ratio = (pressure_pa / cap).clamp(0.0, 1.5);
                    let (removed, _) = col.take_depth(sink_m * ratio.min(1.0));
                    if removed > 1e-6 {
                        self.heights[idx] = col.height_m();
                        cell_changed = true;
                    }
                }
                cell_changed |= col.apply_pressure(pressure_pa, 1.0 / 60.0);
                if cell_changed {
                    cx0 = cx0.min(x);
                    cz0 = cz0.min(z);
                    cx1 = cx1.max(x + 1);
                    cz1 = cz1.max(z + 1);
                    changed = true;
                }
            }
        }
        if !changed {
            return None;
        }
        let rect = DirtyRect::align_to_jolt_block(cx0, cz0, cx1, cz1)?;
        self.dirty_chunks.mark_rect(rect);
        self.revision += 1;
        Some(rect)
    }

    /// Queue surface contact pressure (Pa) for irreversible compaction on the
    /// next [`Self::step_soil_flow_and_compaction`] call.
    pub fn apply_surface_pressure(&mut self, center_x: f32, center_z: f32, radius_m: f32, pressure_pa: f32) {
        if !radius_m.is_finite() || radius_m <= 0.0 || !pressure_pa.is_finite() || pressure_pa < 1_000.0 {
            return;
        }
        let (x0, z0) = Self::world_to_cell(center_x - radius_m, center_z - radius_m);
        let (x1, z1) = Self::world_to_cell(center_x + radius_m, center_z + radius_m);
        for z in z0..=z1 {
            for x in x0..=x1 {
                let [wx, wz] = Self::cell_center_xz(x, z);
                if (wx - center_x).hypot(wz - center_z) > radius_m {
                    continue;
                }
                let idx = Self::cell_index(x, z);
                self.pending_pressure_pa[idx] = self.pending_pressure_pa[idx].max(pressure_pa);
                if !self.queued_load[idx] {
                    self.queued_load[idx] = true;
                    self.loaded_cells.push(idx);
                }
            }
        }
    }

    /// Advance 8-way angle-of-repose soil flow and queued irreversible compaction.
    ///
    /// Strictly volume-conserving: every outgoing flux debits exact depth `dh` from
    /// source cell `i` via `take_depth` and credits the exact returned depth to
    /// destination cell `j` via `add_depth`.
    pub fn step_soil_flow_and_compaction(&mut self, dt: f32) -> Result<SoilFlowReport, SoilSimError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(SoilSimError::InvalidTimestep { dt });
        }
        if dt == 0.0 {
            return Ok(SoilFlowReport::default());
        }

        let mut dirty_union: Option<DirtyRect> = None;
        let mut compacted_cells = 0_usize;

        // 1. Process queued surface pressure compaction.
        let loaded = std::mem::take(&mut self.loaded_cells);
        for idx in loaded {
            self.queued_load[idx] = false;
            let pressure = std::mem::take(&mut self.pending_pressure_pa[idx]);
            if self.cols[idx].apply_pressure(pressure, dt) {
                compacted_cells += 1;
                let (x, z) = (idx % TERRAIN_GRID_SIZE, idx / TERRAIN_GRID_SIZE);
                self.dirty_chunks.mark_cell(x, z);
                if let Some(r) = DirtyRect::align_to_jolt_block(x, z, x + 1, z + 1) {
                    dirty_union = Some(dirty_union.map_or(r, |u| u.union(r)));
                }
            }
        }

        // 2. Propose 8-way angle-of-repose fluxes from immutable elevation snapshot.
        let todo = std::mem::take(&mut self.active_flow);
        let active_cells = todo.len();
        let vmax = 1.15_f32;
        let mut proposed: Vec<(usize, usize, usize, f32, f32)> = Vec::new();

        for i in todo {
            self.queued_flow[i] = false;
            let old_speed = std::mem::take(&mut self.slip_speed[i]);
            let col = self.cols[i];
            let avail = col.removable_depth_m();
            if avail <= 1e-6 {
                continue;
            }
            let spec = col.effective_surface_material().spec();
            let scale = 0.85 + 0.23 * col.compaction_01;
            let trigger = spec.slope_tan(false) * scale;
            let stop = spec.slope_tan(true) * scale;
            let ix = i % TERRAIN_GRID_SIZE;
            let iz = i / TERRAIN_GRID_SIZE;
            let hi = self.heights[i];

            let mut total_flux = 0.0_f32;
            let mut max_flux = 0.0_f32;
            let mut candidates = [(0_usize, 0.0_f32, 0.0_f32); 8];

            for (k, (dx, dz)) in FLOW_DIRS.into_iter().enumerate() {
                let nx = ix.wrapping_add_signed(dx);
                let nz = iz.wrapping_add_signed(dz);
                if nx >= TERRAIN_GRID_SIZE || nz >= TERRAIN_GRID_SIZE {
                    continue;
                }
                let j = Self::cell_index(nx, nz);
                let dh = hi - self.heights[j];
                let run = if k < 4 {
                    TERRAIN_CELL_SIZE_M
                } else {
                    TERRAIN_CELL_SIZE_M * std::f32::consts::SQRT_2
                };
                let threshold = run * if old_speed[k] > 0.0 { stop } else { trigger };
                if dh <= threshold {
                    continue;
                }
                let excess = dh - run * stop;
                let accel = 9.81 * excess / dh.hypot(run);
                let next_v = (old_speed[k] + dt * accel).min(vmax);
                let flux = (excess * 0.13).min(0.5 * dt * (old_speed[k] + next_v))
                    * TERRAIN_CELL_SIZE_M
                    / run;
                if flux > 1e-6 {
                    candidates[k] = (j, flux, next_v);
                    total_flux += flux;
                    max_flux = max_flux.max(flux);
                }
            }

            if total_flux <= 1e-6 {
                continue;
            }
            // Limit total outgoing depth so a cell never over-empties or oscillates.
            let budget = max_flux.min(avail).min(vmax * dt);
            for (k, (j, flux, next_v)) in candidates.into_iter().enumerate() {
                if flux <= 0.0 {
                    continue;
                }
                let share = budget * (flux / total_flux);
                if share > 1e-6 {
                    proposed.push((i, j, k, share, next_v));
                }
            }
        }

        // 3. Debit all sources before crediting destinations (exact volume conservation).
        let mut transfers: Vec<(usize, usize, f32, SoilMaterial)> = Vec::with_capacity(proposed.len());
        let mut moved_volume_m3 = 0.0_f64;
        for (i, j, k, share, next_v) in proposed {
            let (removed, mat) = self.cols[i].take_depth(share);
            if removed > 0.0 {
                self.slip_speed[i][k] = next_v;
                transfers.push((i, j, removed, mat));
                moved_volume_m3 += f64::from(removed) * f64::from(TERRAIN_CELL_AREA_M2);
            }
        }

        for (i, j, dh, mat) in transfers {
            self.cols[j].add_depth(dh, mat);
            self.heights[i] = self.cols[i].height_m();
            self.heights[j] = self.cols[j].height_m();
            let (ix, iz) = (i % TERRAIN_GRID_SIZE, i / TERRAIN_GRID_SIZE);
            let (jx, jz) = (j % TERRAIN_GRID_SIZE, j / TERRAIN_GRID_SIZE);
            self.enqueue_flow_neighborhood(ix, iz);
            self.enqueue_flow_neighborhood(jx, jz);
            self.dirty_chunks.mark_cell(ix, iz);
            self.dirty_chunks.mark_cell(jx, jz);
            if let Some(ri) = DirtyRect::align_to_jolt_block(ix, iz, ix + 1, iz + 1) {
                dirty_union = Some(dirty_union.map_or(ri, |u| u.union(ri)));
            }
            if let Some(rj) = DirtyRect::align_to_jolt_block(jx, jz, jx + 1, jz + 1) {
                dirty_union = Some(dirty_union.map_or(rj, |u| u.union(rj)));
            }
        }

        let mut dirty_rects = Vec::new();
        if let Some(rect) = dirty_union {
            dirty_rects.push(rect);
            self.revision += 1;
        }

        Ok(SoilFlowReport {
            dirty_rects,
            moved_volume_m3,
            active_cells,
            compacted_cells,
        })
    }

    /// Generate a seam-exact `33x33` vertex mesh for chunk `(chunk_x, chunk_z)`.
    pub fn build_chunk_mesh(
        &self,
        chunk_x: usize,
        chunk_z: usize,
    ) -> Result<TerrainChunkMesh, SoilSimError> {
        if chunk_x >= TERRAIN_CHUNKS_PER_SIDE || chunk_z >= TERRAIN_CHUNKS_PER_SIDE {
            return Err(SoilSimError::ChunkOutOfRange {
                chunk_x,
                chunk_z,
                max_per_side: TERRAIN_CHUNKS_PER_SIDE,
            });
        }
        let side_verts = TERRAIN_CHUNK_CELLS + 1;
        let vert_count = side_verts * side_verts;
        let mut positions = Vec::with_capacity(vert_count);
        let mut normals = Vec::with_capacity(vert_count);
        let mut uvs = Vec::with_capacity(vert_count);
        let mut colors = Vec::with_capacity(vert_count);

        let base_x = chunk_x * TERRAIN_CHUNK_CELLS;
        let base_z = chunk_z * TERRAIN_CHUNK_CELLS;
        let rnd = |mut i: u32| -> f32 {
            i = i.wrapping_mul(0x9E37_79B9);
            i ^= i >> 16;
            i = i.wrapping_mul(0x7FEB_352D);
            i ^= i >> 15;
            (i >> 8) as f32 / 16_777_216.0
        };

        for lz in 0..side_verts {
            let gz = (base_z + lz).min(TERRAIN_GRID_SIZE - 1);
            for lx in 0..side_verts {
                let gx = (base_x + lx).min(TERRAIN_GRID_SIZE - 1);
                let [wx, wz] = Self::cell_center_xz(gx, gz);
                let col = self.column(gx, gz);
                let h = self.height_cell(gx, gz);
                let n = self.cell_normal(gx, gz);
                positions.push([wx, h, wz]);
                normals.push(n);
                uvs.push([
                    gx as f32 / TERRAIN_GRID_SIZE as f32,
                    gz as f32 / TERRAIN_GRID_SIZE as f32,
                ]);

                // Neighborhood cavity ambient occlusion & curvature (dirtTown R9 relief shading).
                let hl = self.height_cell(gx.saturating_sub(1), gz);
                let hr = self.height_cell((gx + 1).min(TERRAIN_GRID_SIZE - 1), gz);
                let hd = self.height_cell(gx, gz.saturating_sub(1));
                let hu = self.height_cell(gx, (gz + 1).min(TERRAIN_GRID_SIZE - 1));
                let lap = hl + hr + hd + hu - 4.0 * h; // > 0 in concave trenches/ruts, < 0 on crests
                let ao = (1.0 - lap.clamp(0.0, 0.28) * 1.95).clamp(0.42, 1.0);
                let crest_lift = (-lap).clamp(0.0, 0.20) * 0.85;
                let slope_01 = (1.0 - n[1]).clamp(0.0, 1.0);

                let seed = (gx + gz * TERRAIN_GRID_SIZE) as u32;
                let micro = 0.94 + 0.12 * rnd(seed);
                let macro_patch = 0.96
                    + 0.045 * (wx * 0.42 + wz * 0.31).sin()
                    + 0.035 * (wx * 0.19 - wz * 0.27).cos();

                let mat = col.effective_surface_material();
                let mut dirt_rgb = mat.spec().rgb_f32();
                if mat == SoilMaterial::Dirt {
                    // Richer warm loam base closer to dirtTown soil tint.
                    dirt_rgb = [
                        dirt_rgb[0] * 0.96 + 0.04,
                        dirt_rgb[1] * 0.92,
                        dirt_rgb[2] * 0.86,
                    ];
                }
                // Fresh-cut exposed trench subsurface is darker, moister, and warmer umber.
                let cut_depth = (-h).clamp(0.0, 0.30) / 0.30;
                let cut_mul = 1.0 - 0.34 * cut_depth;
                let cut_soil = [
                    dirt_rgb[0] * 0.86 * cut_mul,
                    dirt_rgb[1] * 0.68 * cut_mul,
                    dirt_rgb[2] * 0.56 * cut_mul,
                ];
                let bare_01 = (1.0 - col.grass_01).clamp(0.0, 1.0);
                let sub_blend = (cut_depth * 0.85 + slope_01 * bare_01 * 0.55).clamp(0.0, 1.0);
                let berm_01 = (h / 0.18).clamp(0.0, 1.0) * bare_01;
                let mut soil_rgb = [
                    (dirt_rgb[0] * (1.0 - sub_blend) + cut_soil[0] * sub_blend)
                        * (1.0 + 0.16 * berm_01 + 0.14 * crest_lift),
                    (dirt_rgb[1] * (1.0 - sub_blend) + cut_soil[1] * sub_blend)
                        * (1.0 + 0.14 * berm_01 + 0.12 * crest_lift),
                    (dirt_rgb[2] * (1.0 - sub_blend) + cut_soil[2] * sub_blend)
                        * (1.0 + 0.10 * berm_01 + 0.08 * crest_lift),
                ];
                let dust = (1.08 - 0.38 * col.wetness_01 - 0.14 * col.compaction_01) * micro;
                for ch in &mut soil_rgb {
                    *ch *= dust;
                }

                // Natural meadow turf variation (matching dirtTown `mesh.rs::tile`).
                let grass_t = (0.48
                    + 0.22 * (wx * 0.54 + wz * 0.38).sin()
                    + 0.18 * (wx - wz * 0.24).cos())
                .clamp(0.0, 1.0);
                let meadow_rgb = [
                    (0.36 + (0.54 - 0.36) * grass_t) * macro_patch * (0.96 + 0.08 * rnd(seed + 136)),
                    (0.49 + (0.64 - 0.49) * grass_t) * macro_patch * (0.96 + 0.08 * rnd(seed + 136)),
                    (0.20 + (0.31 - 0.20) * grass_t) * macro_patch * (0.96 + 0.08 * rnd(seed + 136)),
                ];

                let g = (col.grass_01 * (1.0 - 0.35 * col.tread_01)).clamp(0.0, 1.0);
                let darken = ao * (1.0 - 0.26 * col.tread_01 - 0.09 * col.compaction_01 - 0.12 * slope_01 * bare_01);
                colors.push([
                    ((soil_rgb[0] * (1.0 - g) + meadow_rgb[0] * g) * darken).clamp(0.0, 1.0),
                    ((soil_rgb[1] * (1.0 - g) + meadow_rgb[1] * g) * darken).clamp(0.0, 1.0),
                    ((soil_rgb[2] * (1.0 - g) + meadow_rgb[2] * g) * darken).clamp(0.0, 1.0),
                    1.0,
                ]);
            }
        }

        let mut indices = Vec::with_capacity(TERRAIN_CHUNK_CELLS * TERRAIN_CHUNK_CELLS * 6);
        for lz in 0..TERRAIN_CHUNK_CELLS {
            for lx in 0..TERRAIN_CHUNK_CELLS {
                let i00 = (lz * side_verts + lx) as u32;
                let i10 = i00 + 1;
                let i01 = i00 + side_verts as u32;
                let i11 = i01 + 1;
                // CCW winding for Y-up front face (+Y normal).
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }

        Ok(TerrainChunkMesh {
            chunk_x,
            chunk_z,
            positions,
            normals,
            uvs,
            colors,
            indices,
        })
    }

    fn enqueue_flow_neighborhood(&mut self, x: usize, z: usize) {
        self.enqueue_flow_cell(x, z);
        for (dx, dz) in FLOW_DIRS {
            let nx = x.wrapping_add_signed(dx);
            let nz = z.wrapping_add_signed(dz);
            if nx < TERRAIN_GRID_SIZE && nz < TERRAIN_GRID_SIZE {
                self.enqueue_flow_cell(nx, nz);
            }
        }
    }

    #[inline]
    fn enqueue_flow_cell(&mut self, x: usize, z: usize) {
        let idx = Self::cell_index(x, z);
        if !self.queued_flow[idx] {
            self.queued_flow[idx] = true;
            self.active_flow.push(idx);
        }
    }

    pub(crate) fn excavate_cell_internal(
        &mut self,
        x: usize,
        z: usize,
        depth_m: f32,
    ) -> Option<(f32, SoilMaterial, DirtyRect)> {
        let idx = Self::cell_index(x, z);
        let (removed, mat) = self.cols[idx].take_depth(depth_m);
        if removed <= 1e-6 {
            return None;
        }
        self.heights[idx] = self.cols[idx].height_m();
        self.enqueue_flow_neighborhood(x, z);
        self.dirty_chunks.mark_cell(x, z);
        self.revision += 1;
        let rect = DirtyRect::align_to_jolt_block(x, z, x + 1, z + 1)?;
        Some((removed, mat, rect))
    }

    pub(crate) fn deposit_cell_internal(
        &mut self,
        x: usize,
        z: usize,
        depth_m: f32,
        mat: SoilMaterial,
    ) -> Option<DirtyRect> {
        if depth_m <= 1e-6 {
            return None;
        }
        let idx = Self::cell_index(x, z);
        self.cols[idx].add_depth(depth_m, mat);
        self.heights[idx] = self.cols[idx].height_m();
        self.enqueue_flow_neighborhood(x, z);
        self.dirty_chunks.mark_cell(x, z);
        self.revision += 1;
        DirtyRect::align_to_jolt_block(x, z, x + 1, z + 1)
    }
}

#[cfg(test)]
mod relief_tests {
    use super::*;

    #[test]
    fn dirty_chunk_mark_cell_includes_normal_halo_across_seams() {
        let mut bs = DirtyChunkBitset::empty();
        // Cell x=33 is local lx=1 inside chunk 1; central-difference normal of chunk 0's seam (x=32) reads x=33.
        bs.mark_cell(33, 10);
        assert!(bs.is_dirty(1, 0));
        assert!(bs.is_dirty(0, 0));
        let mut bs2 = DirtyChunkBitset::empty();
        bs2.mark_cell(31, 10);
        assert!(bs2.is_dirty(0, 0));
        assert!(bs2.is_dirty(1, 0));
    }

    #[test]
    fn excavated_trench_is_darker_and_tilted_compared_to_raised_berm() {
        let mut s = TerrainSurface::new_flat(SoilMaterial::Dirt);
        let _ = s.sculpt_trench(-2.0, 0.0, 2.0, 0.0, 1.8, 0.28);
        let _ = s.deposit_pile(0.0, 2.5, 1.1, 0.26, SoilMaterial::Dirt);
        let chunk = s.build_chunk_mesh(6, 6).unwrap();
        let luma = |c: [f32; 4]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let mut trench_min_luma = 1.0_f32;
        let mut berm_max_luma = 0.0_f32;
        let mut tilted_normals = 0usize;
        for i in 0..chunk.positions.len() {
            let y = chunk.positions[i][1];
            let l = luma(chunk.colors[i]);
            if y < -0.20 {
                trench_min_luma = trench_min_luma.min(l);
            }
            if y > 0.18 {
                berm_max_luma = berm_max_luma.max(l);
            }
            if chunk.normals[i][1] < 0.96 {
                tilted_normals += 1;
            }
        }
        assert!(tilted_normals > 4, "expected sloped trench/berm normals");
        assert!(
            trench_min_luma + 0.12 < berm_max_luma,
            "expected strong depth relief contrast: trench={trench_min_luma:.3} vs berm={berm_max_luma:.3}"
        );
    }
}
