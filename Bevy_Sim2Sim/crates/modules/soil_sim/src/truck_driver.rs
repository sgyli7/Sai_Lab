//! Heavy 20-ton articulated test-truck command generator for the nested
//! macro/micro playground demo (`50 Hz` Macro <-> `200 Hz` Micro).

use serde::{Deserialize, Serialize};

/// Operating profile for the playground 20-ton test truck.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub enum HeavyTruckDriverMode {
    #[default]
    Idle,
    CruiseForward,
    TurningArc {
        steer_rad: f32,
    },
    FigureEight {
        period_s: f32,
        steer_amp_rad: f32,
    },
    StopAndHold,
}

/// Configuration matching the verified M1 nested 20-ton truck benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeavyTruckDriverConfig {
    pub truck_mass_kg: f32,
    /// Peak longitudinal force (N) — `6800 N` gives `~0.34 m/s^2`, safely
    /// within the Goose neutral-hold and walking ZMP envelope.
    pub max_drive_force_n: f32,
    pub ramp_time_s: f32,
    pub cruise_speed_mps: f32,
    pub max_steer_rad: f32,
    pub brake_gain_n_per_mps: f32,
}

impl Default for HeavyTruckDriverConfig {
    fn default() -> Self {
        Self {
            truck_mass_kg: 20_000.0,
            max_drive_force_n: 6_800.0,
            ramp_time_s: 0.60,
            cruise_speed_mps: 1.20,
            max_steer_rad: 0.35,
            brake_gain_n_per_mps: 14_000.0,
        }
    }
}

/// Macro-step drive/steer/brake command emitted for the 20-ton truck.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HeavyTruckCommand {
    /// World-space force vector (N, Y-up) applied to the truck chassis COM.
    pub drive_force_world_n: [f32; 3],
    /// Front-axle target steer angle (radians, clamped to `±max_steer_rad`).
    pub front_steer_rad: f32,
    /// Normalized brake effort (`0.0..=1.0`).
    pub brake_01: f32,
    /// Active throttle ramp factor (`0.0..=1.0`).
    pub ramp_factor_01: f32,
}

/// Stateful kinematic/torque command generator for the heavy test truck.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeavyTruckDriver {
    pub config: HeavyTruckDriverConfig,
    mode: HeavyTruckDriverMode,
    elapsed_s: f32,
    mode_time_s: f32,
}

impl HeavyTruckDriver {
    pub fn new(config: HeavyTruckDriverConfig, mode: HeavyTruckDriverMode) -> Self {
        Self {
            config,
            mode,
            elapsed_s: 0.0,
            mode_time_s: 0.0,
        }
    }

    pub fn mode(&self) -> HeavyTruckDriverMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: HeavyTruckDriverMode) {
        if self.mode != mode {
            self.mode = mode;
            self.mode_time_s = 0.0;
        }
    }

    pub fn reset(&mut self) {
        self.elapsed_s = 0.0;
        self.mode_time_s = 0.0;
    }

    /// Compute one macro-step command using the truck's Y-up pose and linear velocity.
    ///
    /// `rot_xyzw` follows the Jolt/Bevy convention where chassis forward is local `+X`.
    pub fn step(
        &mut self,
        dt: f32,
        rot_xyzw: [f32; 4],
        linvel_world_mps: [f32; 3],
    ) -> HeavyTruckCommand {
        let dt_safe = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        self.elapsed_s += dt_safe;
        self.mode_time_s += dt_safe;

        let [qx, qy, qz, qw] = rot_xyzw;
        let fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz);
        let fwd_z = 2.0 * (qx * qz - qw * qy);
        let fwd_len = fwd_x.hypot(fwd_z);
        let (fx, fz) = if fwd_len > 1e-6 {
            (fwd_x / fwd_len, fwd_z / fwd_len)
        } else {
            (1.0, 0.0)
        };
        let speed_fwd = linvel_world_mps[0] * fx + linvel_world_mps[2] * fz;

        let ramp_denom = self.config.ramp_time_s.max(1e-3);
        let ramp = (self.mode_time_s / ramp_denom).clamp(0.0, 1.0);
        let max_f = self.config.max_drive_force_n.max(0.0);
        let max_steer = self.config.max_steer_rad.max(0.0);

        match self.mode {
            HeavyTruckDriverMode::Idle => HeavyTruckCommand::default(),
            HeavyTruckDriverMode::StopAndHold => {
                let brake_f = (-speed_fwd * self.config.brake_gain_n_per_mps)
                    .clamp(-max_f * 1.5, max_f * 1.5);
                HeavyTruckCommand {
                    drive_force_world_n: [brake_f * fx, 0.0, brake_f * fz],
                    front_steer_rad: 0.0,
                    brake_01: if speed_fwd.abs() > 0.01 { 1.0 } else { 0.0 },
                    ramp_factor_01: 0.0,
                }
            }
            HeavyTruckDriverMode::CruiseForward => {
                let f = self.speed_regulated_force(speed_fwd, max_f, ramp);
                HeavyTruckCommand {
                    drive_force_world_n: [f * fx, 0.0, f * fz],
                    front_steer_rad: 0.0,
                    brake_01: if f < 0.0 {
                        (-f / max_f.max(1.0)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    ramp_factor_01: ramp,
                }
            }
            HeavyTruckDriverMode::TurningArc { steer_rad } => {
                let f = self.speed_regulated_force(speed_fwd, max_f, ramp);
                HeavyTruckCommand {
                    drive_force_world_n: [f * fx, 0.0, f * fz],
                    front_steer_rad: steer_rad.clamp(-max_steer, max_steer),
                    brake_01: if f < 0.0 {
                        (-f / max_f.max(1.0)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    ramp_factor_01: ramp,
                }
            }
            HeavyTruckDriverMode::FigureEight {
                period_s,
                steer_amp_rad,
            } => {
                let period = period_s.max(2.0);
                let phase = std::f32::consts::TAU * (self.mode_time_s / period);
                let steer = (steer_amp_rad * phase.sin()).clamp(-max_steer, max_steer);
                let f = self.speed_regulated_force(speed_fwd, max_f, ramp);
                HeavyTruckCommand {
                    drive_force_world_n: [f * fx, 0.0, f * fz],
                    front_steer_rad: steer,
                    brake_01: if f < 0.0 {
                        (-f / max_f.max(1.0)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    ramp_factor_01: ramp,
                }
            }
        }
    }

    fn speed_regulated_force(&self, speed_fwd: f32, max_f: f32, ramp: f32) -> f32 {
        let target = self.config.cruise_speed_mps.max(0.0);
        let err = target - speed_fwd;
        if err >= 0.0 {
            let taper = (err / 0.35).clamp(0.0, 1.0);
            max_f * ramp * taper
        } else {
            (err * self.config.brake_gain_n_per_mps).max(-max_f)
        }
    }
}
