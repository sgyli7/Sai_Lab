//! M3 Bevy `0.20.1` (`wgpu 30`) GPU XPBD loose-grain simulation crate.
//!
//! Shares `soil_sim_minigame::GpuGrainState` (`144 B`) and produces zero-copy
//! `GrainVisualInstanceGpu` (`32 B`) buffers matching `rendering_minigame::soil_visual`.

pub mod buffers;
pub mod feedback;
pub mod grain_render;
pub mod pipeline;

pub use buffers::{
    GpuGrainPod, GpuParams, GpuToolBody, GrainVisualInstanceGpu, HASH_BUCKET_COUNT,
    SoilGpuBuffers, SoilGpuConfig,
};
pub use feedback::{
    DEPOSIT_HEADER_WORDS, DEPOSIT_STRIDE_WORDS, FEEDBACK_BUFFER_BYTES, FEEDBACK_BUFFER_WORDS,
    FIXED_POINT_SCALE, GrainFeedbackConfig, GrainStepFeedback, GrainToolDescriptor,
    GrainToolKind, MAX_DEPOSITS_PER_STEP, MAX_GPU_TOOLS, ToolImpulseFeedback,
    clamp_tool_feedback, decode_feedback_words,
};
pub use grain_render::{GRAIN_INSTANCED_WGSL, GrainViewUniform, validate_grain_render_wgsl};
pub use pipeline::{SOIL_XPBD_WGSL, SoilGpuError, SoilGpuPipeline, SoilGpuRunner, validate_soil_wgsl};

#[cfg(feature = "bevy_plugin")]
pub use grain_render::bevy_pass::GrainRenderResources;
#[cfg(feature = "bevy_plugin")]
pub use pipeline::bevy_plugin::{
    SoilGpuFeedbackState, SoilGpuFrameInput, SoilGpuPlugin, SoilGpuRenderState,
};
