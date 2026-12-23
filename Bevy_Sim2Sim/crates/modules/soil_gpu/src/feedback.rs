//! Compact `< 4 KB` GPU->CPU impulse feedback, deposit events, and mass-ratio
//! safety clamping for light robots vs heavy bulldozer blades.

use serde::{Deserialize, Serialize};
use soil_sim_minigame::GrainDepositEvent;

/// Fixed-point scaling factor matching `soil_xpbd.wgsl` (`4096.0`).
pub const FIXED_POINT_SCALE: f32 = 4096.0;
/// Maximum number of active dynamic tool/body colliders passed to the GPU solver.
pub const MAX_GPU_TOOLS: usize = 8;
/// Header word count preceding deposit records inside `feedback_outbox`.
pub const DEPOSIT_HEADER_WORDS: usize = 64;
/// `u32`/`i32` words per serialized deposit record (`32 B`).
pub const DEPOSIT_STRIDE_WORDS: usize = 8;
/// Upper bound on deposit events per step so total readback stays `< 4 KB` (`3840 B`).
pub const MAX_DEPOSITS_PER_STEP: usize = 112;
/// Total feedback readback buffer size in bytes (`3840 B < 4096 B`).
pub const FEEDBACK_BUFFER_WORDS: usize =
    DEPOSIT_HEADER_WORDS + MAX_DEPOSITS_PER_STEP * DEPOSIT_STRIDE_WORDS;
pub const FEEDBACK_BUFFER_BYTES: usize = FEEDBACK_BUFFER_WORDS * std::mem::size_of::<i32>();

const _: () = assert!(FEEDBACK_BUFFER_BYTES < 4096);

/// Tool interaction class controlling contact geometry and feedback clamping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GrainToolKind {
    /// Curved bulldozer moldboard (`19.17 t` — receives 100% raw impulse/torque).
    DozerBlade,
    /// Oriented box / track shoe / stationary blocking plate.
    BoxCollider,
    /// Light robot body/foot capsule/box (`|dv| <= 0.15 * g * dt_macro` clamp).
    LightRobot,
}

impl GrainToolKind {
    pub const fn shader_code(self) -> f32 {
        match self {
            GrainToolKind::DozerBlade => 1.0,
            GrainToolKind::BoxCollider => 2.0,
            GrainToolKind::LightRobot => 3.0,
        }
    }
}

/// CPU-side dynamic tool descriptor uploaded into `Params.tools[i]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrainToolDescriptor {
    pub kind: GrainToolKind,
    /// World origin/edge at end of macro step (`t1`).
    pub edge_world: [f32; 3],
    pub right_world: [f32; 3],
    pub up_world: [f32; 3],
    pub front_world: [f32; 3],
    /// Macro-step displacement `t1 - t0` (world m).
    pub motion_world: [f32; 3],
    /// Half-width `x`, height (or half-height) `y`, half-depth `z` (m).
    pub size: [f32; 3],
    /// Relative quaternion `q_prev * conj(q_curr)` in `xyzw`.
    pub prev_rel_rot_xyzw: [f32; 4],
    pub friction: f32,
    pub restitution: f32,
    pub tread_speed_mps: f32,
    pub mass_kg: f32,
}

impl Default for GrainToolDescriptor {
    fn default() -> Self {
        Self {
            kind: GrainToolKind::BoxCollider,
            edge_world: [0.0; 3],
            right_world: [1.0, 0.0, 0.0],
            up_world: [0.0, 1.0, 0.0],
            front_world: [0.0, 0.0, -1.0],
            motion_world: [0.0; 3],
            size: [0.5, 0.5, 0.5],
            prev_rel_rot_xyzw: [0.0, 0.0, 0.0, 1.0],
            friction: 0.48,
            restitution: 0.05,
            tread_speed_mps: 0.0,
            mass_kg: 19_170.0,
        }
    }
}

/// Decoded 3D linear impulse (`N*s`), angular impulse (`N*m*s`), and averaged force/torque
/// returned from the GPU for one tool slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolImpulseFeedback {
    pub tool_index: usize,
    pub linear_impulse_ns: [f32; 3],
    pub angular_impulse_nms: [f32; 3],
    pub avg_force_n: [f32; 3],
    pub avg_torque_nm: [f32; 3],
    pub clamped: bool,
}

/// Full compact feedback decoded from one `< 4 KB` GPU readback buffer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GrainStepFeedback {
    pub awake_grains: u32,
    pub total_deposit_candidates: u32,
    pub tool_impulses: Vec<ToolImpulseFeedback>,
    pub deposits: Vec<GrainDepositEvent>,
}

/// Safety clamp configuration preventing light robots from launching off loose grains
/// while passing 100% raw impulse/moment to heavy equipment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrainFeedbackConfig {
    /// Maximum velocity jump ratio for light robots (`|dv| <= ratio * g * dt_macro`).
    pub light_robot_dv_clamp_ratio: f32,
    pub gravity_mps2: f32,
}

impl Default for GrainFeedbackConfig {
    fn default() -> Self {
        Self {
            light_robot_dv_clamp_ratio: 0.15,
            gravity_mps2: 9.81,
        }
    }
}

/// Apply mass-ratio safety clamping for [`GrainToolKind::LightRobot`] while
/// preserving 100% raw impulse & torque for [`GrainToolKind::DozerBlade`] and heavy boxes.
pub fn clamp_tool_feedback(
    kind: GrainToolKind,
    mass_kg: f32,
    dt_macro: f32,
    raw_linear_ns: [f32; 3],
    raw_angular_nms: [f32; 3],
    cfg: GrainFeedbackConfig,
) -> ([f32; 3], [f32; 3], bool) {
    if kind != GrainToolKind::LightRobot {
        return (raw_linear_ns, raw_angular_nms, false);
    }
    let m = mass_kg.max(1e-3);
    let max_dv = cfg.light_robot_dv_clamp_ratio.max(0.0) * cfg.gravity_mps2 * dt_macro.max(0.0);
    let max_j = m * max_dv;
    let mag = (raw_linear_ns[0] * raw_linear_ns[0]
        + raw_linear_ns[1] * raw_linear_ns[1]
        + raw_linear_ns[2] * raw_linear_ns[2])
        .sqrt();
    if mag <= max_j || mag <= 1e-9 {
        return (raw_linear_ns, raw_angular_nms, false);
    }
    let s = max_j / mag;
    (
        [
            raw_linear_ns[0] * s,
            raw_linear_ns[1] * s,
            raw_linear_ns[2] * s,
        ],
        [
            raw_angular_nms[0] * s,
            raw_angular_nms[1] * s,
            raw_angular_nms[2] * s,
        ],
        true,
    )
}

/// Decode the compact `< 4 KB` `feedback_outbox` word slice into [`GrainStepFeedback`].
pub fn decode_feedback_words(
    words: &[i32],
    tools: &[GrainToolDescriptor],
    dt_macro: f32,
    cfg: GrainFeedbackConfig,
) -> GrainStepFeedback {
    if words.len() < DEPOSIT_HEADER_WORDS {
        return GrainStepFeedback::default();
    }
    let dt_inv = 1.0 / dt_macro.max(1e-6);
    let total_deposit_candidates = words[0].max(0) as u32;
    let awake_grains = words[2].max(0) as u32;

    let mut tool_impulses = Vec::with_capacity(tools.len().min(MAX_GPU_TOOLS));
    for (idx, tool) in tools.iter().take(MAX_GPU_TOOLS).enumerate() {
        let base = 4 + idx * 6;
        let raw_j = [
            words[base] as f32 / FIXED_POINT_SCALE,
            words[base + 1] as f32 / FIXED_POINT_SCALE,
            words[base + 2] as f32 / FIXED_POINT_SCALE,
        ];
        let raw_t = [
            words[base + 3] as f32 / FIXED_POINT_SCALE,
            words[base + 4] as f32 / FIXED_POINT_SCALE,
            words[base + 5] as f32 / FIXED_POINT_SCALE,
        ];
        let (lin_j, ang_j, clamped) =
            clamp_tool_feedback(tool.kind, tool.mass_kg, dt_macro, raw_j, raw_t, cfg);
        tool_impulses.push(ToolImpulseFeedback {
            tool_index: idx,
            linear_impulse_ns: lin_j,
            angular_impulse_nms: ang_j,
            avg_force_n: [lin_j[0] * dt_inv, lin_j[1] * dt_inv, lin_j[2] * dt_inv],
            avg_torque_nm: [ang_j[0] * dt_inv, ang_j[1] * dt_inv, ang_j[2] * dt_inv],
            clamped,
        });
    }

    let max_in_buf = ((words.len() - DEPOSIT_HEADER_WORDS) / DEPOSIT_STRIDE_WORDS)
        .min(MAX_DEPOSITS_PER_STEP);
    let emit_n = (total_deposit_candidates as usize).min(max_in_buf);
    let mut deposits = Vec::with_capacity(emit_n);
    for d in 0..emit_n {
        let k = DEPOSIT_HEADER_WORDS + d * DEPOSIT_STRIDE_WORDS;
        deposits.push(GrainDepositEvent {
            pos_m: [
                f32::from_bits(words[k] as u32),
                f32::from_bits(words[k + 1] as u32),
                f32::from_bits(words[k + 2] as u32),
            ],
            volume_m3: f32::from_bits(words[k + 3] as u32),
            material_id: words[k + 4].max(0) as u32,
            slot: words[k + 5].max(0) as u32,
            serial: words[k + 6].max(0) as u32,
            compaction_01: f32::from_bits(words[k + 7] as u32),
        });
    }

    GrainStepFeedback {
        awake_grains,
        total_deposit_candidates,
        tool_impulses,
        deposits,
    }
}
