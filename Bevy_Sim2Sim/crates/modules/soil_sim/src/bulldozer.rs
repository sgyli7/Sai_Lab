//! Multi-body tracked bulldozer specification, `dt`-parameterized kinematic/hydraulic
//! controller (`50 Hz` unified tick), sub-threshold swept blade cutting, M2
//! volume-conserving berm heave, and M3 `wgpu 30` `soil.wgsl` grain ABI contracts.
//!
//! Dimensions, lift-arm kinematics, and traction/portion laws are grounded in
//! `dirtTown/crates/play/src/{arm.rs,sim.rs,ground.rs,soil.wgsl}` (`50 Hz`
//! `dt`-parameterized rather than hardcoded `60 Hz`).

use crate::materials::SoilMaterial;
use crate::surface::{DirtyRect, TERRAIN_CELL_AREA_M2, TERRAIN_CELL_COUNT, TERRAIN_GRID_SIZE, TerrainSurface};
use serde::{Deserialize, Serialize};

/// Exact `144 B` (`9 x vec4`) resident particle record matching `soil.wgsl` `struct Grain`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuGrainState {
    /// World position `xyz` (m) and nominal radius `w` (m).
    pub pos_radius: [f32; 4],
    /// World linear velocity `xyz` (m/s) and effective mass `w` (kg).
    pub vel_mass: [f32; 4],
    /// Substep start position `xyz` and substep index `w`.
    pub start_substep: [f32; 4],
    /// Angular velocity `xyz` (rad/s) and spin angle `w` (rad).
    pub spin_angle: [f32; 4],
    /// `[generation, material_id, still_ticks, contacts]`.
    pub tag: [u32; 4],
    /// `[static_mu, kinetic_mu, rolling_mu, cohesion]`.
    pub law: [f32; 4],
    /// `[age_s, wetness, floor_impulse, nearest_tool_clearance]`.
    pub aux: [f32; 4],
    /// `[cap_depression, support_rise, tool_contact, accumulated_path]`.
    pub burial: [f32; 4],
    /// Bed-relative reference `xyz` and dwell time `w` (s).
    pub still_ref: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuGrainState>() == 144);

/// GPU spawn command matching `soil.wgsl` `struct Spawn` (`80 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GrainSpawnOrder {
    /// World spawn center `xyz` (m) and radius `w` (m).
    pub at_radius: [f32; 4],
    /// `[slot, serial, material_id, qty_units]`.
    pub ids: [u32; 4],
    /// `[static_mu, kinetic_mu, rolling_mu, cohesion]`.
    pub law: [f32; 4],
    /// Initial velocity `xyz` (m/s) and wetness `w`.
    pub extra: [f32; 4],
    /// Source cell XZ / elevation / compaction metadata.
    pub source: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GrainSpawnOrder>() == 80);

/// Deposit handoff event returning a settled GPU grain back to [`TerrainSurface`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct GrainDepositEvent {
    pub pos_m: [f32; 3],
    pub volume_m3: f32,
    pub material_id: u32,
    pub slot: u32,
    pub serial: u32,
    pub compaction_01: f32,
}

/// Multi-body tracked bulldozer physical specification (`19,170 kg` chassis +
/// `2.04 m` hinged lift arm + `4.08 m` wide blade).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BulldozerSpec {
    pub chassis_mass_kg: f32,
    pub chassis_base_height_m: f32,
    pub track_half_gauge_m: f32,
    pub max_track_speed_mps: f32,
    pub traction_limit_n: f32,
    pub track_filter_tau_s: f32,
    pub brake_ramp_time_s: f32,
    /// Hydraulic lift-arm cylinder lever stroke (`2.04 m`).
    pub arm_stroke_m: f32,
    pub arm_pivot_local: [f32; 3],
    pub arm_span_local: [f32; 3],
    pub blade_clevis_local: [f32; 3],
    pub arm_lower_rad: f32,
    pub arm_upper_rad: f32,
    pub arm_rate_rad_s: f32,
    pub arm_valve_window_rad: f32,
    pub lift_force_limit_n: f32,
    pub blade_width_m: f32,
    pub blade_height_m: f32,
    pub blade_depth_m: f32,
    pub blade_angle_rate_rad_s: f32,
    /// Nominal volume per soil grain parcel (`1.25 L = 0.00125 m^3`).
    pub cut_portion_volume_m3: f32,
    /// Minimum fraction of one grain parcel before GPU spawn emission (`0.10`).
    pub min_grain_portion_frac: f32,
    /// Default unified simulation timestep (`50 Hz = 0.02 s`).
    pub default_dt_s: f32,
}

impl Default for BulldozerSpec {
    fn default() -> Self {
        Self {
            chassis_mass_kg: 19_170.0,
            chassis_base_height_m: 0.94,
            track_half_gauge_m: 1.08,
            max_track_speed_mps: 2.60,
            traction_limit_n: 290_000.0,
            track_filter_tau_s: 0.25,
            brake_ramp_time_s: 0.10,
            arm_stroke_m: 2.04,
            arm_pivot_local: [0.0, -0.47, 0.68],
            arm_span_local: [0.0, -0.20, -3.62],
            blade_clevis_local: [0.0, 0.27, 0.18],
            arm_lower_rad: -16.0_f32.to_radians(),
            arm_upper_rad: 25.0_f32.to_radians(),
            arm_rate_rad_s: 0.50,
            arm_valve_window_rad: 0.035,
            lift_force_limit_n: 180_000.0,
            blade_width_m: 4.08,
            blade_height_m: 1.263,
            blade_depth_m: 0.067,
            blade_angle_rate_rad_s: 0.32,
            cut_portion_volume_m3: 0.001_25,
            min_grain_portion_frac: 0.10,
            default_dt_s: 0.02,
        }
    }
}

/// Operator inputs for the tracked bulldozer (`[-1, 1]`, `brake` in `[0, 1]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BulldozerControls {
    pub drive: f32,
    pub steer: f32,
    pub brake: f32,
    pub lift: f32,
    pub pitch: f32,
    pub angle: f32,
    pub tilt: f32,
    pub float_mode: bool,
}

impl BulldozerControls {
    pub fn sanitized(self) -> Self {
        let clamp_sym = |v: f32| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        Self {
            drive: clamp_sym(self.drive),
            steer: clamp_sym(self.steer),
            brake: if self.brake.is_finite() {
                self.brake.clamp(0.0, 1.0)
            } else {
                0.0
            },
            lift: clamp_sym(self.lift),
            pitch: clamp_sym(self.pitch),
            angle: clamp_sym(self.angle),
            tilt: clamp_sym(self.tilt),
            float_mode: self.float_mode,
        }
    }
}

/// World-space cutting-edge frame for the `4.08 m` bulldozer blade.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BladeFrame {
    pub edge_world: [f32; 3],
    pub front_world: [f32; 3],
    pub right_world: [f32; 3],
    pub up_world: [f32; 3],
    /// Blade cutting-edge elevation relative to ground baseline (`m`).
    pub height_m: f32,
}

/// Mutable state of the bulldozer chassis, hydraulic lift arm, and differential tracks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BulldozerState {
    pub pos_world: [f32; 3],
    /// Heading yaw (radians around `+Y`; `0` faces `-Z` matching `dirtTown` blade geometry).
    pub yaw_rad: f32,
    /// Lift-arm cylinder angle command (`[-16°, +25°]`).
    pub arm_cmd_rad: f32,
    /// Measured/simulated lift-arm cylinder angle (`[-16°, +25°]`).
    pub arm_actual_rad: f32,
    /// Blade `[pitch, yaw, roll]` articulation offsets (radians).
    pub blade_angles_rad: [f32; 3],
    pub floating: bool,
    pub track_filtered_norm: [f32; 2],
    pub track_cmd_mps: [f32; 2],
    pub track_travel_m: [f32; 2],
    pub brake_state: f32,
    pub blade_force_n: [f32; 3],
}

impl BulldozerState {
    pub fn spawn_at(pos_xz: [f32; 2], ground_y_m: f32, yaw_rad: f32, spec: &BulldozerSpec) -> Self {
        let carry_rad = (0.25 / spec.arm_stroke_m).clamp(-1.0, 1.0).asin();
        Self {
            pos_world: [pos_xz[0], ground_y_m + spec.chassis_base_height_m, pos_xz[1]],
            yaw_rad,
            arm_cmd_rad: carry_rad,
            arm_actual_rad: carry_rad,
            blade_angles_rad: [0.0; 3],
            floating: false,
            track_filtered_norm: [0.0; 2],
            track_cmd_mps: [0.0; 2],
            track_travel_m: [0.0; 2],
            brake_state: 0.0,
            blade_force_n: [0.0; 3],
        }
    }

    pub fn arm_height_m(&self, spec: &BulldozerSpec) -> f32 {
        spec.arm_stroke_m * self.arm_cmd_rad.sin()
    }

    /// Arm hinge angle solving `pivot + R_x(theta) * span` height cleanly.
    pub fn arm_hinge_rad(&self, spec: &BulldozerSpec) -> f32 {
        let span = spec.arm_span_local;
        let span_len = span[1].hypot(span[2]).max(1e-4);
        let target_sin = ((self.arm_height_m(spec) + span[1]) / span_len).clamp(-1.0, 1.0);
        target_sin.asin() - span[1].atan2(-span[2])
    }

    /// Advance differential track commands, hydraulic lift arm, and chassis pose
    /// using an explicit `dt` (no hardcoded `60 Hz` constant).
    pub fn advance(&mut self, controls: BulldozerControls, dt: f32, spec: &BulldozerSpec) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let c = controls.sanitized();

        // 1. Differential dual-track filter & speed limits (`max_track_speed_mps = 2.6`).
        let left_raw = c.drive + c.steer;
        let right_raw = c.drive - c.steer;
        let scale = left_raw.abs().max(right_raw.abs()).max(1.0);
        let alpha = 1.0 - (-dt / spec.track_filter_tau_s.max(1e-3)).exp();
        self.track_filtered_norm[0] += (left_raw / scale - self.track_filtered_norm[0]) * alpha;
        self.track_filtered_norm[1] += (right_raw / scale - self.track_filtered_norm[1]) * alpha;
        self.brake_state = c.brake.min(self.brake_state + dt / spec.brake_ramp_time_s.max(1e-3));

        let [x, y] = self.track_filtered_norm;
        let ratio = x.abs().min(y.abs()) / x.abs().max(y.abs()).max(1e-6);
        let turn_gain = if x * y < 0.0 {
            0.28 + 0.16 * (1.0 - ratio)
        } else {
            0.44 + 0.56 * (ratio * 2.0).min(1.0)
        };
        let speed_scale = spec.max_track_speed_mps * turn_gain * (1.0 - self.brake_state);
        self.track_cmd_mps = [x * speed_scale, y * speed_scale];

        let linear_v = 0.5 * (self.track_cmd_mps[0] + self.track_cmd_mps[1]);
        let gauge = (2.0 * spec.track_half_gauge_m).max(0.2);
        // Right-handed +Y yaw: local forward is (0, 0, -1), so +yaw turns left (CCW)
        // and left_track > right_track (steer > 0) must turn right (negative yaw_rate).
        let yaw_rate = (self.track_cmd_mps[1] - self.track_cmd_mps[0]) / gauge;
        self.yaw_rad += yaw_rate * dt;
        let (sy, cy) = self.yaw_rad.sin_cos();
        // Local forward is -Z -> world forward = (-sin(yaw), 0, -cos(yaw)).
        self.pos_world[0] += -sy * linear_v * dt;
        self.pos_world[2] += -cy * linear_v * dt;
        self.track_travel_m[0] += self.track_cmd_mps[0] * dt;
        self.track_travel_m[1] += self.track_cmd_mps[1] * dt;

        // 2. Hydraulic lift-arm cylinder (`-16°..+25°`, `0.5 rad/s`, float tracks actual).
        self.floating = c.float_mode;
        if self.floating {
            self.arm_cmd_rad = self.arm_actual_rad;
        } else {
            let next = self.arm_cmd_rad + spec.arm_rate_rad_s * dt * c.lift;
            let lo = self.arm_actual_rad - spec.arm_valve_window_rad;
            let hi = self.arm_actual_rad + spec.arm_valve_window_rad;
            self.arm_cmd_rad = next.clamp(lo, hi);
        }
        self.arm_cmd_rad = self.arm_cmd_rad.clamp(spec.arm_lower_rad, spec.arm_upper_rad);
        self.arm_actual_rad = self.arm_cmd_rad;

        // 3. Blade pitch/yaw/roll articulation.
        let limits = [0.22_f32, 0.44_f32, 0.15_f32];
        let rates = [c.pitch, c.angle, c.tilt];
        for i in 0..3 {
            self.blade_angles_rad[i] =
                (self.blade_angles_rad[i] + rates[i] * spec.blade_angle_rate_rad_s * dt)
                    .clamp(-limits[i], limits[i]);
        }
    }

    /// Compute current world-space blade cutting-edge frame from chassis pose & lift arm.
    pub fn blade_frame(&self, spec: &BulldozerSpec) -> BladeFrame {
        let hinge = self.arm_hinge_rad(spec);
        let (sh, ch) = hinge.sin_cos();
        let span = spec.arm_span_local;
        let rot_span = [
            span[0],
            ch * span[1] - sh * span[2],
            sh * span[1] + ch * span[2],
        ];
        let clevis = spec.blade_clevis_local;
        let local_edge = [
            spec.arm_pivot_local[0] + rot_span[0] - clevis[0],
            spec.arm_pivot_local[1] + rot_span[1] - clevis[1],
            spec.arm_pivot_local[2] + rot_span[2] - clevis[2],
        ];
        let (sy, cy) = self.yaw_rad.sin_cos();
        let rot_y = |v: [f32; 3]| [cy * v[0] + sy * v[2], v[1], -sy * v[0] + cy * v[2]];
        let rel = rot_y(local_edge);
        let edge_world = [
            self.pos_world[0] + rel[0],
            self.pos_world[1] + rel[1],
            self.pos_world[2] + rel[2],
        ];
        let total_yaw = self.yaw_rad - self.blade_angles_rad[1];
        let (bsy, bcy) = total_yaw.sin_cos();
        let front_world = [-bsy, 0.0, -bcy];
        let right_world = [bcy, 0.0, -bsy];
        BladeFrame {
            edge_world,
            front_world,
            right_world,
            up_world: [0.0, 1.0, 0.0],
            height_m: edge_world[1] - (self.pos_world[1] - spec.chassis_base_height_m),
        }
    }
}

/// Output of one bulldozer blade sweep against [`TerrainSurface`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BulldozerCutReport {
    pub dirty_rect: Option<DirtyRect>,
    pub cut_volume_m3: f64,
    pub deposited_berm_volume_m3: f64,
    pub max_cut_depth_m: f32,
    pub spawn_orders: Vec<GrainSpawnOrder>,
}

/// Swept-blade soil cutting controller supporting both M2 volume-conserving berm
/// heave (CPU-only) and M3 GPU grain emission ([`GrainSpawnOrder`]).
#[derive(Debug, Clone)]
pub struct BulldozerCutController {
    subcut_accum_m: Vec<f32>,
    next_serial: u32,
}

impl Default for BulldozerCutController {
    fn default() -> Self {
        Self::new()
    }
}

impl BulldozerCutController {
    pub fn new() -> Self {
        Self {
            subcut_accum_m: vec![0.0; TERRAIN_CELL_COUNT],
            next_serial: 1,
        }
    }

    pub fn reset(&mut self) {
        self.subcut_accum_m.fill(0.0);
        self.next_serial = 1;
    }

    /// Sweep the bulldozer blade from `prev_blade` to `curr_blade`, accumulating
    /// sub-threshold cuts across slow passes (e.g., `50 x 1.6 mm -> ~75-80 mm`).
    ///
    /// - When `emit_gpu_grains == false` (M2 CPU-only): deposits exact excavated
    ///   volume into a forward/lateral berm immediately ahead of the blade.
    /// - When `emit_gpu_grains == true` (M3 GPU-ready): emits discrete
    ///   [`GrainSpawnOrder`] packets matching `soil.wgsl` (`1.25 L` nominal portion).
    #[allow(clippy::too_many_arguments)]
    pub fn step_cut(
        &mut self,
        surface: &mut TerrainSurface,
        prev_blade: &BladeFrame,
        curr_blade: &BladeFrame,
        spec: &BulldozerSpec,
        emit_gpu_grains: bool,
        dt: f32,
    ) -> BulldozerCutReport {
        if !dt.is_finite() || dt <= 0.0 {
            return BulldozerCutReport::default();
        }
        let half_w = spec.blade_width_m * 0.5;
        let fx = curr_blade.front_world[0];
        let fz = curr_blade.front_world[2];
        let flen = fx.hypot(fz).max(1e-6);
        let (fx, fz) = (fx / flen, fz / flen);
        let rx = curr_blade.right_world[0];
        let rz = curr_blade.right_world[2];
        let rlen = rx.hypot(rz).max(1e-6);
        let (rx, rz) = (rx / rlen, rz / rlen);

        let dx_edge = curr_blade.edge_world[0] - prev_blade.edge_world[0];
        let dy_edge = curr_blade.edge_world[1] - prev_blade.edge_world[1];
        let dz_edge = curr_blade.edge_world[2] - prev_blade.edge_world[2];
        let advance = (dx_edge * fx + dz_edge * fz).max(0.0);
        let lower = (-dy_edge).max(0.0);
        let r_bound = half_w + 0.75 + advance;

        let (x0, z0) = TerrainSurface::world_to_cell(
            curr_blade.edge_world[0] - r_bound,
            curr_blade.edge_world[2] - r_bound,
        );
        let (x1, z1) = TerrainSurface::world_to_cell(
            curr_blade.edge_world[0] + r_bound,
            curr_blade.edge_world[2] + r_bound,
        );

        let portion_h = spec.cut_portion_volume_m3 / TERRAIN_CELL_AREA_M2; // ~0.080 m per 1.25 L
        let min_emit_h = portion_h * spec.min_grain_portion_frac;
        let cut_band = advance + lower >= 0.000_05;
        if !cut_band {
            return BulldozerCutReport::default();
        }

        let mut report = BulldozerCutReport::default();
        let mut dirty_union: Option<DirtyRect> = None;
        let mut berm_queue: Vec<(usize, usize, f32, SoilMaterial)> = Vec::new();

        for z in z0..=z1 {
            for x in x0..=x1 {
                let [wx, wz] = TerrainSurface::cell_center_xz(x, z);
                let ex = wx - curr_blade.edge_world[0];
                let ez = wz - curr_blade.edge_world[2];
                let across = ex * rx + ez * rz;
                if across.abs() > half_w {
                    continue;
                }
                let along = ex * fx + ez * fz;
                if along < -0.105 - advance || along > 0.085 {
                    continue;
                }
                let idx = TerrainSurface::cell_index(x, z);
                let h_now = surface.height_cell(x, z);
                let depth = (h_now - curr_blade.edge_world[1]).max(0.0);
                if depth <= 1e-6 {
                    self.subcut_accum_m[idx] = 0.0;
                    continue;
                }
                let incremental =
                    (depth * advance / (along + 0.105 + advance).max(0.026) + lower).min(depth);
                let accum = (self.subcut_accum_m[idx] + incremental).min(depth);

                if emit_gpu_grains {
                    if accum + 1e-5 < min_emit_h {
                        self.subcut_accum_m[idx] = accum;
                        continue;
                    }
                    let debit = accum.min(portion_h);
                    let Some((removed, mat, rect)) = excavate_single_cell(surface, x, z, debit) else {
                        continue;
                    };
                    self.subcut_accum_m[idx] = (accum - removed).max(0.0);
                    report.cut_volume_m3 += f64::from(removed) * f64::from(TERRAIN_CELL_AREA_M2);
                    report.max_cut_depth_m = report.max_cut_depth_m.max(removed);
                    dirty_union = Some(dirty_union.map_or(rect, |u| u.union(rect)));

                    let vol = removed * TERRAIN_CELL_AREA_M2;
                    let radius = ((3.0 * vol) / (4.0 * std::f32::consts::PI)).cbrt().clamp(0.015, 0.065);
                    let mspec = mat.spec();
                    let serial = self.next_serial;
                    self.next_serial = self.next_serial.wrapping_add(1).max(1);
                    let qty_units = (vol / 1.25e-6).round() as u32;
                    report.spawn_orders.push(GrainSpawnOrder {
                        at_radius: [
                            wx + fx * (0.135 + radius),
                            curr_blade.edge_world[1] + radius,
                            wz + fz * (0.135 + radius),
                            radius,
                        ],
                        ids: [0, serial, material_id(mat), qty_units],
                        law: [
                            mspec.friction_static,
                            mspec.friction_kinetic,
                            mspec.rolling_resistance,
                            mspec.bond_pa,
                        ],
                        extra: [fx * (advance / dt).min(2.6), 0.15, fz * (advance / dt).min(2.6), 0.12],
                        source: [x as f32, z as f32, h_now, 0.0],
                    });
                } else {
                    // M2 CPU-only berm heave: accumulate smoothly and transfer exact volume
                    // onto the cell band immediately ahead of the blade (and wing berms).
                    if accum + 1e-5 < 0.004 && accum < depth {
                        self.subcut_accum_m[idx] = accum;
                        continue;
                    }
                    let Some((removed, mat, rect)) = excavate_single_cell(surface, x, z, accum) else {
                        continue;
                    };
                    self.subcut_accum_m[idx] = (accum - removed).max(0.0);
                    report.cut_volume_m3 += f64::from(removed) * f64::from(TERRAIN_CELL_AREA_M2);
                    report.max_cut_depth_m = report.max_cut_depth_m.max(removed);
                    dirty_union = Some(dirty_union.map_or(rect, |u| u.union(rect)));

                    // Forward push + slight lateral wing heave near blade ends.
                    let lateral_bias = if across.abs() > half_w * 0.72 {
                        across.signum() * 0.35
                    } else {
                        0.0
                    };
                    let target_wx = curr_blade.edge_world[0] + rx * (across + lateral_bias) + fx * 0.42;
                    let target_wz = curr_blade.edge_world[2] + rz * (across + lateral_bias) + fz * 0.42;
                    let (tx, tz) = TerrainSurface::world_to_cell(target_wx, target_wz);
                    berm_queue.push((tx, tz, removed, mat));
                }
            }
        }

        for (tx, tz, dh, mat) in berm_queue {
            if let Some(rect) = deposit_single_cell(surface, tx, tz, dh, mat) {
                report.deposited_berm_volume_m3 += f64::from(dh) * f64::from(TERRAIN_CELL_AREA_M2);
                dirty_union = Some(dirty_union.map_or(rect, |u| u.union(rect)));
            }
        }

        report.dirty_rect = dirty_union;
        report
    }
}

fn material_id(mat: SoilMaterial) -> u32 {
    match mat {
        SoilMaterial::Dirt => 0,
        SoilMaterial::Clay => 2,
        SoilMaterial::Sand => 3,
        SoilMaterial::Gravel => 4,
    }
}

fn excavate_single_cell(
    surface: &mut TerrainSurface,
    x: usize,
    z: usize,
    depth_m: f32,
) -> Option<(f32, SoilMaterial, DirtyRect)> {
    if x >= TERRAIN_GRID_SIZE || z >= TERRAIN_GRID_SIZE || depth_m <= 0.0 {
        return None;
    }
    let (removed, mat, rect) = surface.excavate_cell_internal(x, z, depth_m)?;
    Some((removed, mat, rect))
}

fn deposit_single_cell(
    surface: &mut TerrainSurface,
    x: usize,
    z: usize,
    depth_m: f32,
    mat: SoilMaterial,
) -> Option<DirtyRect> {
    if x >= TERRAIN_GRID_SIZE || z >= TERRAIN_GRID_SIZE || depth_m <= 0.0 {
        return None;
    }
    surface.deposit_cell_internal(x, z, depth_m, mat)
}
