//! `wgpu 30` compute pipeline, standalone headless runner, and Bevy `0.20.1`
//! `RenderApp` [`SoilGpuPlugin`] sharing Bevy's single `RenderDevice`/`RenderQueue`.

use std::sync::mpsc;

use bytemuck::cast_slice;
use soil_sim_minigame::{GpuGrainState, TERRAIN_CELL_COUNT};
use thiserror::Error;

use crate::buffers::{GpuGrainPod, GpuParams, HASH_BUCKET_COUNT, SoilGpuBuffers, SoilGpuConfig};
use crate::feedback::{
    FEEDBACK_BUFFER_BYTES, FEEDBACK_BUFFER_WORDS, GrainFeedbackConfig, GrainStepFeedback,
    GrainToolDescriptor, decode_feedback_words,
};

/// Embedded WGSL source for the `wgpu 30` XPBD loose-grain solver.
pub const SOIL_XPBD_WGSL: &str = include_str!("shaders/soil_xpbd.wgsl");

#[derive(Debug, Error)]
pub enum SoilGpuError {
    #[error("WGSL validation error: {0}")]
    ShaderValidation(String),
    #[error("no compatible wgpu 30 adapter found: {0}")]
    NoAdapter(String),
    #[error("wgpu device request failed: {0}")]
    DeviceRequest(String),
    #[error("GPU buffer readback failed: {0}")]
    Readback(String),
    #[error("invalid grain/heightfield input: {0}")]
    InvalidInput(String),
}

/// Validate `soil_xpbd.wgsl` strictly with `naga 30` (frontend parse + validator).
pub fn validate_soil_wgsl() -> Result<naga::Module, SoilGpuError> {
    let module = naga::front::wgsl::parse_str(SOIL_XPBD_WGSL)
        .map_err(|e| SoilGpuError::ShaderValidation(e.emit_to_string(SOIL_XPBD_WGSL)))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .map_err(|e| SoilGpuError::ShaderValidation(e.emit_to_string(SOIL_XPBD_WGSL)))?;
    Ok(module)
}

/// Compiled `wgpu 30` compute kernels + per-substep uniform ring (single GPU submission per macro step).
pub struct SoilGpuPipeline {
    pub config: SoilGpuConfig,
    pub buffers: SoilGpuBuffers,
    bind_group_layout: wgpu::BindGroupLayout,
    params_ring: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
    clear_hash: wgpu::ComputePipeline,
    predict_and_hash: wgpu::ComputePipeline,
    xpbd_solve: wgpu::ComputePipeline,
    velocity_and_restitution: wgpu::ComputePipeline,
    report_and_emit_instances: wgpu::ComputePipeline,
}

impl SoilGpuPipeline {
    /// Build pipelines and buffers on an existing `wgpu::Device` (standalone OR Bevy `RenderDevice`).
    pub fn new(device: &wgpu::Device, config: SoilGpuConfig) -> Self {
        let buffers = SoilGpuBuffers::allocate(device, &config);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soil_xpbd_wgsl"),
            source: wgpu::ShaderSource::Wgsl(SOIL_XPBD_WGSL.into()),
        });

        let storage_entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soil_xpbd_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(1, false), // grains_in
                storage_entry(2, false), // grains_out
                storage_entry(3, false), // hash_head
                storage_entry(4, false), // hash_next
                storage_entry(5, true),  // heightfield
                storage_entry(6, false), // feedback_outbox
                storage_entry(7, false), // instances_out
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soil_xpbd_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipe = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let clear_hash = make_pipe("clear_hash");
        let predict_and_hash = make_pipe("predict_and_hash");
        let xpbd_solve = make_pipe("xpbd_solve");
        let velocity_and_restitution = make_pipe("velocity_and_restitution");
        let report_and_emit_instances = make_pipe("report_and_emit_instances");

        let substeps = config.substeps.max(1) as usize;
        let mut params_ring = Vec::with_capacity(substeps);
        let mut bind_groups = Vec::with_capacity(substeps);
        for s in 0..substeps {
            let pbuf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soil_xpbd_params_sub"),
                size: std::mem::size_of::<GpuParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("soil_xpbd_bg_sub"),
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: pbuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers.grains_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffers.grains_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buffers.hash_head.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buffers.hash_next.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buffers.heightfield.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: buffers.feedback_outbox.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: buffers.instances_out.as_entire_binding(),
                    },
                ],
            });
            let _ = s;
            params_ring.push(pbuf);
            bind_groups.push(bg);
        }

        Self {
            config,
            buffers,
            bind_group_layout,
            params_ring,
            bind_groups,
            clear_hash,
            predict_and_hash,
            xpbd_solve,
            velocity_and_restitution,
            report_and_emit_instances,
        }
    }

    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Upload the full `384x384` heightfield snapshot to the GPU.
    pub fn upload_heightfield(
        &self,
        queue: &wgpu::Queue,
        heights: &[f32],
    ) -> Result<(), SoilGpuError> {
        if heights.len() != TERRAIN_CELL_COUNT {
            return Err(SoilGpuError::InvalidInput(format!(
                "expected {TERRAIN_CELL_COUNT} heightfield samples, got {}",
                heights.len()
            )));
        }
        queue.write_buffer(&self.buffers.heightfield, 0, cast_slice(heights));
        Ok(())
    }

    /// Write one or more resident grain slots starting at `start_slot`.
    pub fn upload_grains(
        &self,
        queue: &wgpu::Queue,
        start_slot: u32,
        grains: &[GpuGrainState],
    ) -> Result<(), SoilGpuError> {
        let end = start_slot as usize + grains.len();
        if end > self.config.grain_capacity as usize {
            return Err(SoilGpuError::InvalidInput(format!(
                "grain upload range {start_slot}..{end} exceeds capacity {}",
                self.config.grain_capacity
            )));
        }
        let pods: Vec<GpuGrainPod> = grains.iter().copied().map(GpuGrainPod::from).collect();
        let byte_off = (start_slot as u64) * std::mem::size_of::<GpuGrainPod>() as u64;
        queue.write_buffer(&self.buffers.grains_in, byte_off, cast_slice(&pods));
        Ok(())
    }

    /// Upload per-substep params and encode one full macro step (`substeps` x XPBD +
    /// report + `< 4 KB` feedback copy into staging slot `0` or `1`) into `encoder`.
    pub fn encode_macro_step_into_slot(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        tools: &[GrainToolDescriptor],
        staging_slot: usize,
    ) {
        let zero_feedback = [0_i32; FEEDBACK_BUFFER_WORDS];
        queue.write_buffer(&self.buffers.feedback_outbox, 0, cast_slice(&zero_feedback));

        let substeps = self.config.substeps.max(1);
        for s in 0..substeps {
            let params = self.config.params_for_substep(s, tools);
            queue.write_buffer(&self.params_ring[s as usize], 0, bytemuck::bytes_of(&params));
        }

        let grain_groups = self.config.grain_capacity.div_ceil(64).max(1);
        let hash_groups = (HASH_BUCKET_COUNT as u32).div_ceil(64);

        for s in 0..substeps {
            let bg = &self.bind_groups[s as usize];
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soil_xpbd_substep"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg, &[]);

            pass.set_pipeline(&self.clear_hash);
            pass.dispatch_workgroups(hash_groups, 1, 1);

            pass.set_pipeline(&self.predict_and_hash);
            pass.dispatch_workgroups(grain_groups, 1, 1);

            pass.set_pipeline(&self.xpbd_solve);
            pass.dispatch_workgroups(grain_groups, 1, 1);

            pass.set_pipeline(&self.velocity_and_restitution);
            pass.dispatch_workgroups(grain_groups, 1, 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soil_xpbd_report"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_groups[0], &[]);
            pass.set_pipeline(&self.report_and_emit_instances);
            pass.dispatch_workgroups(grain_groups, 1, 1);
        }

        // Compact `< 4 KB` feedback copy into selected ping-pong staging slot only.
        let slot = staging_slot & 1;
        encoder.copy_buffer_to_buffer(
            &self.buffers.feedback_outbox,
            0,
            &self.buffers.feedback_staging[slot],
            0,
            FEEDBACK_BUFFER_BYTES as u64,
        );
    }

    pub fn encode_macro_step(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        tools: &[GrainToolDescriptor],
    ) {
        self.encode_macro_step_into_slot(queue, encoder, tools, 0);
    }

    /// Direct zero-copy handle to the GPU-resident `32 B` `GrainVisualInstance` buffer.
    pub fn instances_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.instances_out
    }
}

/// One in-flight `< 4 KB` async readback slot (ping-pong double-buffered).
struct PendingFeedbackReadback {
    rx: std::sync::Mutex<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    tools: Vec<GrainToolDescriptor>,
    dt_macro: f32,
    spawn_seq_done: u64,
}

/// Standalone headless `wgpu 30` compute runner for regression tests and offline checks.
pub struct SoilGpuRunner {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline: SoilGpuPipeline,
    pub feedback_cfg: GrainFeedbackConfig,
    async_pending: [Option<PendingFeedbackReadback>; 2],
    next_async_slot: usize,
}

impl SoilGpuRunner {
    /// Initialize a headless `wgpu 30` device (zero window required) and build the solver.
    pub fn new_headless(config: SoilGpuConfig) -> Result<Self, SoilGpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| SoilGpuError::NoAdapter(e.to_string()))?;
        let (device, queue) = block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("soil_gpu_headless"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| SoilGpuError::DeviceRequest(e.to_string()))?;
        let pipeline = SoilGpuPipeline::new(&device, config);
        Ok(Self {
            device,
            queue,
            pipeline,
            feedback_cfg: GrainFeedbackConfig::default(),
            async_pending: [None, None],
            next_async_slot: 0,
        })
    }

    pub fn upload_heightfield(&self, heights: &[f32]) -> Result<(), SoilGpuError> {
        self.pipeline.upload_heightfield(&self.queue, heights)
    }

    pub fn upload_grains(&self, start_slot: u32, grains: &[GpuGrainState]) -> Result<(), SoilGpuError> {
        self.pipeline.upload_grains(&self.queue, start_slot, grains)
    }

    /// Submit one macro step into the next free ping-pong staging slot without blocking.
    /// Returns `Ok(Some(slot))` if submitted, or `Ok(None)` if both slots are still in flight.
    pub fn submit_macro_async(
        &mut self,
        tools: &[GrainToolDescriptor],
    ) -> Result<Option<usize>, SoilGpuError> {
        let slot = self.next_async_slot & 1;
        if self.async_pending[slot].is_some() {
            return Ok(None);
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("soil_xpbd_async_encoder"),
            });
        self.pipeline
            .encode_macro_step_into_slot(&self.queue, &mut encoder, tools, slot);
        self.queue.submit([encoder.finish()]);

        let slice = self.pipeline.buffers.feedback_staging[slot].slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.async_pending[slot] = Some(PendingFeedbackReadback {
            rx: std::sync::Mutex::new(rx),
            tools: tools.to_vec(),
            dt_macro: self.pipeline.config.dt_macro,
            spawn_seq_done: 0,
        });
        self.next_async_slot = (slot + 1) & 1;
        Ok(Some(slot))
    }

    /// Non-blocking poll draining any completed ping-pong async feedback slots (`PollType::Poll`).
    pub fn drain_ready_async(&mut self) -> Vec<GrainStepFeedback> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        let mut ready = Vec::new();
        for slot in 0..2 {
            let Some(pending) = self.async_pending[slot].take() else {
                continue;
            };
            let recv_res = pending.rx.lock().ok().map(|r| r.try_recv());
            match recv_res {
                Some(Ok(Ok(()))) => {
                    let slice = self.pipeline.buffers.feedback_staging[slot].slice(..);
                    if let Ok(view) = slice.get_mapped_range() {
                        let words: Vec<i32> = cast_slice(&view).to_vec();
                        drop(view);
                        self.pipeline.buffers.feedback_staging[slot].unmap();
                        ready.push(decode_feedback_words(
                            &words,
                            &pending.tools,
                            pending.dt_macro,
                            self.feedback_cfg,
                        ));
                    } else {
                        self.pipeline.buffers.feedback_staging[slot].unmap();
                    }
                }
                Some(Ok(Err(_))) => {
                    self.pipeline.buffers.feedback_staging[slot].unmap();
                }
                Some(Err(mpsc::TryRecvError::Empty)) => {
                    self.async_pending[slot] = Some(pending);
                }
                Some(Err(mpsc::TryRecvError::Disconnected)) | None => {}
            }
        }
        ready
    }

    /// Execute one macro step (`substeps` x XPBD) and read back ONLY the `< 4 KB` feedback packet.
    pub fn step_macro(
        &self,
        tools: &[GrainToolDescriptor],
    ) -> Result<GrainStepFeedback, SoilGpuError> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("soil_xpbd_macro_encoder"),
            });
        self.pipeline
            .encode_macro_step_into_slot(&self.queue, &mut encoder, tools, 0);
        self.queue.submit([encoder.finish()]);

        let slice = self.pipeline.buffers.feedback_staging[0].slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| SoilGpuError::Readback(e.to_string()))?
            .map_err(|e| SoilGpuError::Readback(e.to_string()))?;

        let words: Vec<i32> = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| SoilGpuError::Readback(e.to_string()))?;
            cast_slice(&view).to_vec()
        };
        self.pipeline.buffers.feedback_staging[0].unmap();
        Ok(decode_feedback_words(
            &words,
            tools,
            self.pipeline.config.dt_macro,
            self.feedback_cfg,
        ))
    }

    /// Diagnostic-only readback of active grain slots (used strictly by regression tests).
    pub fn read_grains_debug(&self, count: u32) -> Result<Vec<GpuGrainPod>, SoilGpuError> {
        let n = count.min(self.pipeline.config.grain_capacity) as u64;
        let bytes = n * std::mem::size_of::<GpuGrainPod>() as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soil_gpu_debug_readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("soil_gpu_debug_copy"),
            });
        encoder.copy_buffer_to_buffer(&self.pipeline.buffers.grains_in, 0, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| SoilGpuError::Readback(e.to_string()))?
            .map_err(|e| SoilGpuError::Readback(e.to_string()))?;

        let out = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| SoilGpuError::Readback(e.to_string()))?;
            cast_slice::<u8, GpuGrainPod>(&view).to_vec()
        };
        staging.unmap();
        Ok(out)
    }
}

/// Minimal synchronous poll helper for already-ready / thread-free `wgpu` init futures.
fn block_on_simple<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
    fn clone(p: *const ()) -> RawWaker {
        RawWaker::new(p, &VTABLE)
    }
    fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

// ---------------------------------------------------------------------------
// Bevy 0.20.1 RenderApp integration (shares single RenderDevice / RenderQueue)
// ---------------------------------------------------------------------------

#[cfg(feature = "bevy_plugin")]
pub mod bevy_plugin {
    use super::*;
    use crate::grain_render::bevy_pass::{ensure_grain_render_resources, render_gpu_grains};
    use bevy::core_pipeline::{
        Core3d, Core3dSystems,
        core_3d::{main_opaque_pass_3d, main_transparent_pass_3d},
    };
    use bevy::prelude::*;
    use bevy::render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        renderer::{RenderDevice, RenderQueue},
    };
    use std::sync::{Arc, Mutex};

    /// Main-world commands queued for the `RenderApp` GPU XPBD pass.
    ///
    /// Monotonic sequence counters ensure each heightfield upload, spawn batch,
    /// and macro step executes **once** even when render FPS > 50 Hz fixed step.
    #[derive(Resource, Default, Clone)]
    pub struct SoilGpuFrameInput {
        pub pending_heightfield: Option<Vec<f32>>,
        pub heightfield_seq: u64,
        pub pending_spawns: Vec<(u32, Vec<GpuGrainState>)>,
        pub spawn_seq: u64,
        pub tools: Vec<GrainToolDescriptor>,
        pub step_seq: u64,
    }

    impl SoilGpuFrameInput {
        pub fn queue_heightfield(&mut self, heights: Vec<f32>) {
            self.pending_heightfield = Some(heights);
            self.heightfield_seq = self.heightfield_seq.wrapping_add(1);
        }

        pub fn queue_spawns(&mut self, start_slot: u32, batch: Vec<GpuGrainState>) {
            self.pending_spawns.push((start_slot, batch));
            self.spawn_seq = self.spawn_seq.wrapping_add(1);
        }

        pub fn clear_spawns_if_consumed(&mut self, consumed_seq: u64) {
            if self.spawn_seq == consumed_seq {
                self.pending_spawns.clear();
            }
        }

        pub fn request_step(&mut self, tools: Vec<GrainToolDescriptor>) {
            self.tools = tools;
            self.step_seq = self.step_seq.wrapping_add(1);
        }
    }

    /// Latest compact `< 4 KB` feedback packet published back to the main world.
    #[derive(Resource, Default, Clone)]
    pub struct SoilGpuFeedbackState {
        pub latest: GrainStepFeedback,
        pub last_spawn_seq_consumed: u64,
        pub bridge: Arc<Mutex<Option<(GrainStepFeedback, u64)>>>,
    }

    #[derive(Resource)]
    pub struct SoilGpuRenderState {
        pipeline: SoilGpuPipeline,
        feedback_cfg: GrainFeedbackConfig,
        feedback_bridge: Arc<Mutex<Option<(GrainStepFeedback, u64)>>>,
        last_heightfield_seq: u64,
        last_spawn_seq: u64,
        last_step_seq: u64,
        pending: [Option<PendingFeedbackReadback>; 2],
        next_slot: usize,
    }

    impl SoilGpuRenderState {
        /// Direct zero-copy GPU instance buffer (`32 B` `GrainVisualInstanceGpu`).
        pub fn instances_buffer(&self) -> &wgpu::Buffer {
            self.pipeline.instances_buffer()
        }

        pub fn capacity(&self) -> u32 {
            self.pipeline.config.grain_capacity
        }
    }

    #[derive(Resource, Clone)]
    struct ExtractedSoilGpuFrame {
        input: SoilGpuFrameInput,
    }

    /// Bevy `0.20.1` plugin registering `soil_xpbd.wgsl` inside `RenderApp`,
    /// reusing Bevy's single `RenderDevice` and `RenderQueue`.
    pub struct SoilGpuPlugin {
        pub config: SoilGpuConfig,
        pub feedback_cfg: GrainFeedbackConfig,
    }

    impl Default for SoilGpuPlugin {
        fn default() -> Self {
            Self {
                config: SoilGpuConfig::default(),
                feedback_cfg: GrainFeedbackConfig::default(),
            }
        }
    }

    impl Plugin for SoilGpuPlugin {
        fn build(&self, app: &mut App) {
            let bridge = Arc::new(Mutex::new(None));
            app.init_resource::<SoilGpuFrameInput>()
                .insert_resource(SoilGpuFeedbackState {
                    latest: GrainStepFeedback::default(),
                    last_spawn_seq_consumed: 0,
                    bridge: bridge.clone(),
                })
                .add_systems(PreUpdate, drain_feedback_bridge);

            if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
                render_app
                    .insert_resource(ExtractedSoilGpuFrame {
                        input: SoilGpuFrameInput::default(),
                    })
                    .insert_resource(SoilGpuInitParams {
                        config: self.config,
                        feedback_cfg: self.feedback_cfg,
                        bridge,
                    })
                    .add_systems(ExtractSchedule, extract_soil_gpu_frame)
                    .add_systems(
                        Render,
                        (
                            ensure_render_pipeline,
                            ensure_grain_render_resources.after(ensure_render_pipeline),
                            run_soil_gpu_step.after(ensure_render_pipeline),
                        )
                            .in_set(RenderSystems::PrepareResources),
                    )
                    .add_systems(
                        Core3d,
                        render_gpu_grains
                            .after(main_opaque_pass_3d)
                            .before(main_transparent_pass_3d)
                            .in_set(Core3dSystems::MainPass),
                    );
            }
        }
    }

    #[derive(Resource)]
    struct SoilGpuInitParams {
        config: SoilGpuConfig,
        feedback_cfg: GrainFeedbackConfig,
        bridge: Arc<Mutex<Option<(GrainStepFeedback, u64)>>>,
    }

    fn drain_feedback_bridge(
        mut state: ResMut<SoilGpuFeedbackState>,
        mut input: ResMut<SoilGpuFrameInput>,
    ) {
        let taken = state.bridge.lock().ok().and_then(|mut guard| guard.take());
        if let Some((fb, spawn_seq)) = taken {
            state.latest = fb;
            state.last_spawn_seq_consumed = spawn_seq;
            input.clear_spawns_if_consumed(spawn_seq);
        }
    }

    fn extract_soil_gpu_frame(
        main_input: Extract<Res<SoilGpuFrameInput>>,
        mut extracted: ResMut<ExtractedSoilGpuFrame>,
    ) {
        extracted.input = main_input.clone();
    }

    fn ensure_render_pipeline(
        mut commands: Commands,
        render_device: Res<RenderDevice>,
        init: Option<Res<SoilGpuInitParams>>,
        existing: Option<Res<SoilGpuRenderState>>,
    ) {
        if existing.is_some() {
            return;
        }
        if let Some(init) = init {
            let pipeline = SoilGpuPipeline::new(render_device.wgpu_device(), init.config);
            commands.insert_resource(SoilGpuRenderState {
                pipeline,
                feedback_cfg: init.feedback_cfg,
                feedback_bridge: init.bridge.clone(),
                last_heightfield_seq: 0,
                last_spawn_seq: 0,
                last_step_seq: 0,
                pending: [None, None],
                next_slot: 0,
            });
        }
    }

    fn run_soil_gpu_step(
        render_device: Res<RenderDevice>,
        render_queue: Res<RenderQueue>,
        extracted: Res<ExtractedSoilGpuFrame>,
        state: Option<ResMut<SoilGpuRenderState>>,
    ) {
        let Some(mut state) = state else {
            return;
        };
        let dev = render_device.wgpu_device();

        // 1. Non-blocking poll draining any already-completed ping-pong async readback slot.
        //    ZERO `wait_indefinitely()` calls so the GPU pipeline never stalls!
        let _ = dev.poll(wgpu::PollType::Poll);
        for slot in 0..2 {
            let Some(pending) = state.pending[slot].take() else {
                continue;
            };
            let recv_res = pending.rx.lock().ok().map(|r| r.try_recv());
            match recv_res {
                Some(Ok(Ok(()))) => {
                    let slice = state.pipeline.buffers.feedback_staging[slot].slice(..);
                    if let Ok(view) = slice.get_mapped_range() {
                        let words: Vec<i32> = cast_slice(&view).to_vec();
                        drop(view);
                        state.pipeline.buffers.feedback_staging[slot].unmap();
                        if let Ok(mut guard) = state.feedback_bridge.lock() {
                            let new_fb = decode_feedback_words(
                                &words,
                                &pending.tools,
                                pending.dt_macro,
                                state.feedback_cfg,
                            );
                            // Merge deposits when multiple async slots finish before PreUpdate
                            // so tombstoned GrainDepositEvents are never dropped.
                            match guard.as_mut() {
                                Some((existing, prev_seq)) => {
                                    existing.deposits.extend(new_fb.deposits);
                                    existing.total_deposit_candidates = existing
                                        .total_deposit_candidates
                                        .saturating_add(new_fb.total_deposit_candidates);
                                    existing.awake_grains = new_fb.awake_grains;
                                    existing.tool_impulses = new_fb.tool_impulses;
                                    *prev_seq = (*prev_seq).max(pending.spawn_seq_done);
                                }
                                None => {
                                    *guard = Some((new_fb, pending.spawn_seq_done));
                                }
                            }
                        }
                    } else {
                        state.pipeline.buffers.feedback_staging[slot].unmap();
                    }
                }
                Some(Ok(Err(_))) => {
                    state.pipeline.buffers.feedback_staging[slot].unmap();
                }
                Some(Err(mpsc::TryRecvError::Empty)) => {
                    state.pending[slot] = Some(pending);
                }
                Some(Err(mpsc::TryRecvError::Disconnected)) | None => {}
            }
        }

        // 2. Deduplicated heightfield & spawn uploads.
        if extracted.input.heightfield_seq != state.last_heightfield_seq {
            if let Some(hf) = &extracted.input.pending_heightfield {
                let _ = state.pipeline.upload_heightfield(&render_queue, hf);
            }
            state.last_heightfield_seq = extracted.input.heightfield_seq;
        }
        if extracted.input.spawn_seq != state.last_spawn_seq {
            for (start, batch) in &extracted.input.pending_spawns {
                let _ = state.pipeline.upload_grains(&render_queue, *start, batch);
            }
            state.last_spawn_seq = extracted.input.spawn_seq;
        }

        // 3. Dispatch new macro step into the next free ping-pong slot (deferred 1 frame if both busy).
        if extracted.input.step_seq == state.last_step_seq {
            return;
        }
        let slot = state.next_slot & 1;
        if state.pending[slot].is_some() {
            return;
        }
        state.last_step_seq = extracted.input.step_seq;
        let spawn_seq_done = state.last_spawn_seq;

        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bevy_soil_xpbd_encoder"),
        });
        state.pipeline.encode_macro_step_into_slot(
            &render_queue,
            &mut encoder,
            &extracted.input.tools,
            slot,
        );
        render_queue.submit([encoder.finish()]);

        let slice = state.pipeline.buffers.feedback_staging[slot].slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = dev.poll(wgpu::PollType::Poll);
        state.pending[slot] = Some(PendingFeedbackReadback {
            rx: std::sync::Mutex::new(rx),
            tools: extracted.input.tools.clone(),
            dt_macro: state.pipeline.config.dt_macro,
            spawn_seq_done,
        });
        state.next_slot = (slot + 1) & 1;
    }
}
