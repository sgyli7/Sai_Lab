//! GPU buffer layouts and shared allocation matching `soil_xpbd.wgsl`,
//! `soil_sim_minigame::GpuGrainState` (`144 B`), and `GrainVisualInstance` (`32 B`).

use bytemuck::{Pod, Zeroable};
use soil_sim_minigame::{
    GpuGrainState, TERRAIN_CELL_COUNT, TERRAIN_CELL_SIZE_M, TERRAIN_GRID_SIZE, TERRAIN_ORIGIN_M,
};

use crate::feedback::{
    FEEDBACK_BUFFER_BYTES, GrainToolDescriptor, MAX_DEPOSITS_PER_STEP, MAX_GPU_TOOLS,
};

/// Spatial hash bucket count matching `HASH_BUCKETS` in `soil_xpbd.wgsl`.
pub const HASH_BUCKET_COUNT: usize = 131_072;

/// `bytemuck`-safe mirror of `soil_sim_minigame::GpuGrainState` (`144 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuGrainPod {
    pub pos_radius: [f32; 4],
    pub vel_mass: [f32; 4],
    pub start_substep: [f32; 4],
    pub spin_angle: [f32; 4],
    pub tag: [u32; 4],
    pub law: [f32; 4],
    pub aux: [f32; 4],
    pub burial: [f32; 4],
    pub still_ref: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuGrainPod>() == 144);
const _: () = assert!(std::mem::size_of::<GpuGrainPod>() == std::mem::size_of::<GpuGrainState>());

impl From<GpuGrainState> for GpuGrainPod {
    fn from(g: GpuGrainState) -> Self {
        Self {
            pos_radius: g.pos_radius,
            vel_mass: g.vel_mass,
            start_substep: g.start_substep,
            spin_angle: g.spin_angle,
            tag: g.tag,
            law: g.law,
            aux: g.aux,
            burial: g.burial,
            still_ref: g.still_ref,
        }
    }
}

/// Exact `32 B` GPU instancing record written directly by `soil_xpbd.wgsl`,
/// matching `rendering_minigame::soil_visual::GrainVisualInstance` bit-for-bit.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GrainVisualInstanceGpu {
    pub pos_radius: [f32; 4],
    pub color_mat: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GrainVisualInstanceGpu>() == 32);

/// Uniform `ToolBody` struct (`112 B`) matching `soil_xpbd.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuToolBody {
    pub edge: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub front: [f32; 4],
    pub motion: [f32; 4],
    pub size: [f32; 4],
    pub prev_rot: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuToolBody>() == 112);

impl GpuToolBody {
    pub fn from_descriptor(d: &GrainToolDescriptor) -> Self {
        Self {
            edge: [d.edge_world[0], d.edge_world[1], d.edge_world[2], 1.0],
            right: [d.right_world[0], d.right_world[1], d.right_world[2], d.restitution],
            up: [d.up_world[0], d.up_world[1], d.up_world[2], d.friction],
            front: [d.front_world[0], d.front_world[1], d.front_world[2], d.kind.shader_code()],
            motion: [d.motion_world[0], d.motion_world[1], d.motion_world[2], d.tread_speed_mps],
            size: [d.size[0], d.size[1], d.size[2], 0.0],
            prev_rot: d.prev_rel_rot_xyzw,
        }
    }
}

/// Uniform `Params` buffer matching `soil_xpbd.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct GpuParams {
    pub limits: [u32; 4],
    pub step: [f32; 4],
    pub terrain: [f32; 4],
    pub misc: [f32; 4],
    pub tools: [GpuToolBody; MAX_GPU_TOOLS],
}

/// Solver configuration (`50 Hz x 10 substeps = 500 Hz`, `dt_sub = 0.002 s` default).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoilGpuConfig {
    pub grain_capacity: u32,
    pub dt_macro: f32,
    pub substeps: u32,
    pub compliance: f32,
    pub relaxation: f32,
    pub gravity_mps2: f32,
    pub max_speed_mps: f32,
    pub deposit_dwell_s: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub cell_size: f32,
    pub grid_size: u32,
}

impl Default for SoilGpuConfig {
    fn default() -> Self {
        Self {
            grain_capacity: 16_384,
            dt_macro: 0.02,
            substeps: 10,
            compliance: 1.0e-6,
            relaxation: 0.85,
            gravity_mps2: 9.81,
            max_speed_mps: 8.0,
            deposit_dwell_s: 0.10,
            origin_x: TERRAIN_ORIGIN_M,
            origin_z: TERRAIN_ORIGIN_M,
            cell_size: TERRAIN_CELL_SIZE_M,
            grid_size: TERRAIN_GRID_SIZE as u32,
        }
    }
}

impl SoilGpuConfig {
    pub fn dt_sub(&self) -> f32 {
        self.dt_macro / self.substeps.max(1) as f32
    }

    pub fn params_for_substep(&self, substep_idx: u32, tools: &[GrainToolDescriptor]) -> GpuParams {
        let mut gpu_tools = [GpuToolBody::default(); MAX_GPU_TOOLS];
        let tool_count = tools.len().min(MAX_GPU_TOOLS);
        for (i, t) in tools.iter().take(tool_count).enumerate() {
            gpu_tools[i] = GpuToolBody::from_descriptor(t);
        }
        GpuParams {
            limits: [
                self.grain_capacity,
                MAX_DEPOSITS_PER_STEP as u32,
                self.substeps.max(1),
                tool_count as u32,
            ],
            step: [self.dt_sub(), self.dt_macro, self.compliance, self.relaxation],
            terrain: [
                self.origin_x,
                self.origin_z,
                self.cell_size,
                self.grid_size as f32,
            ],
            misc: [
                substep_idx as f32,
                self.gravity_mps2,
                self.max_speed_mps,
                self.deposit_dwell_s,
            ],
            tools: gpu_tools,
        }
    }
}

/// Complete set of resident GPU buffers shared by standalone runner and Bevy `RenderApp`.
pub struct SoilGpuBuffers {
    pub grains_in: wgpu::Buffer,
    pub grains_out: wgpu::Buffer,
    pub hash_head: wgpu::Buffer,
    pub hash_next: wgpu::Buffer,
    pub heightfield: wgpu::Buffer,
    pub feedback_outbox: wgpu::Buffer,
    /// Double-buffered (2-slot) ping-pong staging buffers for non-blocking async `< 4 KB` readback.
    pub feedback_staging: [wgpu::Buffer; 2],
    pub instances_out: wgpu::Buffer,
    pub capacity: u32,
}

impl SoilGpuBuffers {
    pub fn allocate(device: &wgpu::Device, cfg: &SoilGpuConfig) -> Self {
        let cap = cfg.grain_capacity.max(1) as u64;
        let grains_bytes = cap * std::mem::size_of::<GpuGrainPod>() as u64;
        let next_bytes = cap * std::mem::size_of::<u32>() as u64;
        let hash_bytes = (HASH_BUCKET_COUNT * std::mem::size_of::<u32>()) as u64;
        let hf_bytes = (TERRAIN_CELL_COUNT * std::mem::size_of::<f32>()) as u64;
        let inst_bytes = cap * std::mem::size_of::<GrainVisualInstanceGpu>() as u64;

        let make_storage = |label, size, extra: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };

        let grains_in = make_storage(
            "soil_gpu_grains_in",
            grains_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let grains_out = make_storage("soil_gpu_grains_out", grains_bytes, wgpu::BufferUsages::empty());
        let hash_head = make_storage("soil_gpu_hash_head", hash_bytes, wgpu::BufferUsages::empty());
        let hash_next = make_storage("soil_gpu_hash_next", next_bytes, wgpu::BufferUsages::empty());
        let heightfield = make_storage("soil_gpu_heightfield", hf_bytes, wgpu::BufferUsages::COPY_DST);
        let feedback_outbox = make_storage(
            "soil_gpu_feedback_outbox",
            FEEDBACK_BUFFER_BYTES as u64,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let make_staging = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: FEEDBACK_BUFFER_BYTES as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let feedback_staging = [
            make_staging("soil_gpu_feedback_staging_0"),
            make_staging("soil_gpu_feedback_staging_1"),
        ];
        // Zero-copy vertex/instance buffer ready for M3 RenderApp instanced drawing.
        let instances_out = make_storage(
            "soil_gpu_instances_out",
            inst_bytes,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
        );

        Self {
            grains_in,
            grains_out,
            hash_head,
            hash_next,
            heightfield,
            feedback_outbox,
            feedback_staging,
            instances_out,
            capacity: cfg.grain_capacity,
        }
    }
}
