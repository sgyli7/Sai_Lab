//! Error types for deformable soil simulation and terrain sculpting.

use thiserror::Error;

/// Errors returned by `soil_sim_minigame` operations.
#[derive(Debug, Error)]
pub enum SoilSimError {
    #[error("non-finite terrain parameter `{field}`: {value}")]
    NonFinite { field: &'static str, value: f32 },

    #[error("invalid timestep dt={dt} (must be finite and >= 0)")]
    InvalidTimestep { dt: f32 },

    #[error("chunk coordinates ({chunk_x}, {chunk_z}) out of range (max {max_per_side})")]
    ChunkOutOfRange {
        chunk_x: usize,
        chunk_z: usize,
        max_per_side: usize,
    },

    #[error("dirty rect {x}..+{w}, {z}..+{h} exceeds grid size {grid_size}")]
    RectOutOfBounds {
        x: usize,
        z: usize,
        w: usize,
        h: usize,
        grid_size: usize,
    },

    #[error("station asset error: {0}")]
    StationAsset(String),
}
