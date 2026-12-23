//! Self-contained zero-copy GPU-instanced dirt-clod renderer for Bevy `0.20.1` (`wgpu 30`).
//!
//! Renders `SoilGpuBuffers::instances_out` (`32 B` `GrainVisualInstanceGpu`) directly
//! inside Bevy's 3D main pass with ZERO CPU grain readback.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use crate::pipeline::SoilGpuError;

/// Embedded WGSL source for zero-copy GPU-instanced clod rendering.
pub const GRAIN_INSTANCED_WGSL: &str = include_str!("shaders/grain_instanced.wgsl");

/// Validate `grain_instanced.wgsl` strictly with `naga 30`.
pub fn validate_grain_render_wgsl() -> Result<naga::Module, SoilGpuError> {
    let module = naga::front::wgsl::parse_str(GRAIN_INSTANCED_WGSL)
        .map_err(|e| SoilGpuError::ShaderValidation(e.emit_to_string(GRAIN_INSTANCED_WGSL)))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .map_err(|e| SoilGpuError::ShaderValidation(e.emit_to_string(GRAIN_INSTANCED_WGSL)))?;
    Ok(module)
}

/// Uniform block matching `GrainViewUniform` in `grain_instanced.wgsl` (`112 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GrainViewUniform {
    pub view_proj: [[f32; 4]; 4],
    pub sun_dir: [f32; 4],
    pub ambient_sky: [f32; 4],
    pub ambient_ground: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GrainViewUniform>() == 112);

#[cfg(feature = "bevy_plugin")]
pub mod bevy_pass {
    use super::*;
    use crate::pipeline::bevy_plugin::SoilGpuRenderState;
    use bevy::prelude::*;
    use bevy::render::{
        camera::ExtractedCamera,
        render_resource::{BindGroup, RenderPipeline},
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, Msaa, ViewDepthStencilTexture, ViewTarget},
    };
    use wgpu::TextureFormat;

    /// Render-world resources for drawing active GPU grains directly from `instances_out`.
    #[derive(Resource)]
    pub struct GrainRenderResources {
        shader: wgpu::ShaderModule,
        bgl: wgpu::BindGroupLayout,
        pipeline_layout: wgpu::PipelineLayout,
        view_uniform_buf: wgpu::Buffer,
        bind_group: BindGroup,
        pipelines: HashMap<(TextureFormat, TextureFormat, u32), RenderPipeline>,
        capacity: u32,
    }

    impl GrainRenderResources {
        pub fn new(device: &wgpu::Device, instances_buf: &wgpu::Buffer, capacity: u32) -> Self {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("grain_instanced_wgsl"),
                source: wgpu::ShaderSource::Wgsl(GRAIN_INSTANCED_WGSL.into()),
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("grain_instanced_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("grain_instanced_layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let view_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grain_view_uniform"),
                size: std::mem::size_of::<GrainViewUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = BindGroup::from(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grain_instanced_bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: view_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: instances_buf.as_entire_binding(),
                    },
                ],
            }));
            Self {
                shader,
                bgl,
                pipeline_layout,
                view_uniform_buf,
                bind_group,
                pipelines: HashMap::new(),
                capacity,
            }
        }

        fn ensure_pipeline(
            &mut self,
            device: &wgpu::Device,
            color_format: TextureFormat,
            depth_format: TextureFormat,
            sample_count: u32,
        ) -> &RenderPipeline {
            let key = (color_format, depth_format, sample_count);
            self.pipelines.entry(key).or_insert_with(|| {
                let _ = &self.bgl;
                RenderPipeline::from(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("grain_instanced_pipeline"),
                    layout: Some(&self.pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &self.shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &self.shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: color_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: Some(wgpu::Face::Back),
                        front_face: wgpu::FrontFace::Ccw,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(true),
                        // Bevy 3D uses reverse-Z depth (`GreaterEqual`).
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: sample_count,
                        mask: !0,
                        alpha_to_coverage_enabled: false,
                    },
                    multiview_mask: None,
                    cache: None,
                }))
            })
        }
    }

    pub(crate) fn ensure_grain_render_resources(
        mut commands: Commands,
        render_device: Res<RenderDevice>,
        soil_state: Option<Res<SoilGpuRenderState>>,
        existing: Option<Res<GrainRenderResources>>,
    ) {
        if existing.is_some() {
            return;
        }
        if let Some(soil) = soil_state {
            let res = GrainRenderResources::new(
                render_device.wgpu_device(),
                soil.instances_buffer(),
                soil.capacity(),
            );
            commands.insert_resource(res);
        }
    }

    pub(crate) fn render_gpu_grains(
        view: ViewQuery<(
            &ExtractedCamera,
            &ExtractedView,
            &ViewTarget,
            &ViewDepthStencilTexture,
            &Msaa,
        )>,
        render_device: Res<RenderDevice>,
        render_queue: Res<RenderQueue>,
        resources: Option<ResMut<GrainRenderResources>>,
        mut ctx: RenderContext,
    ) {
        let Some(mut res) = resources else {
            return;
        };
        if res.capacity == 0 {
            return;
        }
        let (camera, extracted_view, target, depth, msaa) = view.into_inner();
        let view_proj = extracted_view.clip_from_world.unwrap_or_else(|| {
            extracted_view.clip_from_view
                * Mat4::from(extracted_view.world_from_view.affine()).inverse()
        });
        let u = GrainViewUniform {
            view_proj: view_proj.to_cols_array_2d(),
            // Crisp warm daylight sun matching goose_app.rs DirectionalLight (YXZ +52 yaw, -32 pitch).
            sun_dir: [0.668, 0.530, 0.522, 1.15],
            ambient_sky: [0.22, 0.28, 0.38, 1.0],
            ambient_ground: [0.11, 0.085, 0.065, 1.0],
        };
        render_queue.write_buffer(&res.view_uniform_buf, 0, bytemuck::bytes_of(&u));

        let color_fmt = target.main_texture_format();
        let depth_fmt = depth.texture().format();
        let samples = msaa.samples();
        let dev = render_device.wgpu_device();
        let capacity = res.capacity;
        let _ = res.ensure_pipeline(dev, color_fmt, depth_fmt, samples);
        let Some(pipeline) = res.pipelines.get(&(color_fmt, depth_fmt, samples)) else {
            return;
        };

        let color_attachments = [Some(target.get_color_attachment())];
        let depth_stencil_attachment = Some(depth.get_attachment(wgpu::StoreOp::Store));
        let mut pass = ctx.begin_tracked_render_pass(wgpu::RenderPassDescriptor {
            label: Some("soil_gpu_grains_pass"),
            color_attachments: &color_attachments,
            depth_stencil_attachment,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(vp) = &camera.viewport {
            pass.set_viewport(
                vp.physical_position.x as f32,
                vp.physical_position.y as f32,
                vp.physical_size.x as f32,
                vp.physical_size.y as f32,
                vp.depth.start,
                vp.depth.end,
            );
        }
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, &res.bind_group, &[]);
        // 8 octahedron faces = 24 vertices per instance, zero-copy from `instances_out`.
        pass.draw(0..24, 0..capacity);
    }
}
