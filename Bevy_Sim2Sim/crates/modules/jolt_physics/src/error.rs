//! Error types returned by the safe Rust Jolt 5.6.0 wrapper.

use robot_minigame::contract::RobotError;
use thiserror::Error;

/// Errors emitted by `jolt_physics_minigame`.
#[derive(Debug, Error)]
pub enum JoltError {
    /// Native `sai_jolt.dll` ABI version differed from expected `SAI_JOLT_ABI_VERSION`.
    #[error("sai_jolt ABI version mismatch: got {got}, expected {expected}")]
    AbiMismatch { got: u32, expected: u32 },

    /// Native constructor returned a null opaque handle.
    #[error("sai_jolt returned null handle while creating {0}")]
    NullHandle(&'static str),

    /// Native call rejected arguments or returned an invalid body/constraint handle.
    #[error("invalid argument for {0}")]
    InvalidArgument(String),

    /// Native C ABI call returned a non-zero error status.
    #[error("sai_jolt call '{op}' failed with status {code}")]
    NativeCallFailed { op: &'static str, code: i32 },

    /// Caller passed non-finite floating-point input.
    #[error("non-finite value in {0}")]
    NonFinite(&'static str),

    /// Upstream robot contract, ONNX policy, or basis conversion error.
    #[error(transparent)]
    Robot(#[from] RobotError),

    /// Filesystem I/O failure (e.g. loading frozen sole OBJ assets).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
