//! Soil material parameters grounded in the `dirtTown` unit system.
//!
//! Reference values (density, swell, bearing pressure, yield/cut threshold,
//! compaction target pressure, repose/slip angles, and RGB tint) align with
//! `dirtTown/crates/play/src/soil.rs` (`law()`), extended with continuum
//! normal stiffness/damping (`Pa/m`, `Pa*s/m`) for Jolt soft-ground contact.

use serde::{Deserialize, Serialize};

/// Organic turf/topsoil reference constants (`dirtTown` material index 1).
pub const TOPSOIL_DENSITY_KG_M3: f32 = 1300.0;
pub const TOPSOIL_SWELL: f32 = 0.30;
pub const TOPSOIL_BEARING_PA: f32 = 250_000.0;
pub const TOPSOIL_YIELD_PA: f32 = 60_000.0;
pub const TOPSOIL_PACK_AT_PA: f32 = 44_000.0;
pub const TOPSOIL_REPOSE_DEG: f32 = 45.0;
pub const TOPSOIL_SLIP_DEG: f32 = 30.0;

/// Bedrock reference constants (`dirtTown` material index 5).
pub const BEDROCK_DENSITY_KG_M3: f32 = 2700.0;
pub const BEDROCK_BEARING_PA: f32 = 3_000_000.0;
pub const BEDROCK_STIFFNESS_PA_PER_M: f32 = 25_000_000.0;
pub const BEDROCK_DAMPING_PA_S_PER_M: f32 = 600_000.0;

/// Primary deformable soil categories used across M1-M3.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoilMaterial {
    #[default]
    Dirt,
    Sand,
    Clay,
    Gravel,
}

impl SoilMaterial {
    pub const ALL: [SoilMaterial; 4] = [
        SoilMaterial::Dirt,
        SoilMaterial::Sand,
        SoilMaterial::Clay,
        SoilMaterial::Gravel,
    ];

    /// Compact identifier suitable for HUD display and JSON logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            SoilMaterial::Dirt => "dirt",
            SoilMaterial::Sand => "sand",
            SoilMaterial::Clay => "clay",
            SoilMaterial::Gravel => "gravel",
        }
    }

    /// Physical material specification for this soil category.
    pub const fn spec(self) -> SoilMaterialSpec {
        match self {
            SoilMaterial::Dirt => SoilMaterialSpec {
                density_kg_m3: 1600.0,
                swell: 0.25,
                bearing_p_max_pa: 410_000.0,
                stiffness_pa_per_m: 4_100_000.0,
                damping_pa_s_per_m: 200_000.0,
                cut_threshold_pa: 100_000.0,
                pack_at_pa: 55_000.0,
                repose_deg: 50.0,
                slip_deg: 28.0,
                friction_static: 0.85,
                friction_kinetic: 0.68,
                rolling_resistance: 1.11,
                bond_pa: 4.0,
                rgb_hex: 0xA6_71_46,
            },
            SoilMaterial::Sand => SoilMaterialSpec {
                density_kg_m3: 1600.0,
                swell: 0.15,
                bearing_p_max_pa: 350_000.0,
                stiffness_pa_per_m: 3_200_000.0,
                damping_pa_s_per_m: 160_000.0,
                cut_threshold_pa: 50_000.0,
                pack_at_pa: 55_000.0,
                repose_deg: 34.0,
                slip_deg: 25.0,
                friction_static: 0.55,
                friction_kinetic: 0.44,
                rolling_resistance: 0.60,
                bond_pa: 0.0,
                rgb_hex: 0xD7_B4_7D,
            },
            SoilMaterial::Clay => SoilMaterialSpec {
                density_kg_m3: 1600.0,
                swell: 0.25,
                bearing_p_max_pa: 400_000.0,
                stiffness_pa_per_m: 4_800_000.0,
                damping_pa_s_per_m: 260_000.0,
                cut_threshold_pa: 100_000.0,
                pack_at_pa: 67_000.0,
                repose_deg: 50.0,
                slip_deg: 32.0,
                friction_static: 1.20,
                friction_kinetic: 0.96,
                rolling_resistance: 1.20,
                bond_pa: 40.0,
                rgb_hex: 0x9C_5A_42,
            },
            SoilMaterial::Gravel => SoilMaterialSpec {
                density_kg_m3: 1800.0,
                swell: 0.10,
                bearing_p_max_pa: 600_000.0,
                stiffness_pa_per_m: 8_000_000.0,
                damping_pa_s_per_m: 320_000.0,
                cut_threshold_pa: 270_000.0,
                pack_at_pa: 55_000.0,
                repose_deg: 38.0,
                slip_deg: 28.0,
                friction_static: 0.78,
                friction_kinetic: 0.624,
                rolling_resistance: 0.70,
                bond_pa: 0.0,
                rgb_hex: 0x98_87_76,
            },
        }
    }
}

/// Complete physical parameter row for a soil material.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SoilMaterialSpec {
    pub density_kg_m3: f32,
    pub swell: f32,
    /// Peak bearing pressure `p_max` (Pa) for fully compacted dry soil.
    pub bearing_p_max_pa: f32,
    /// Continuum vertical stiffness (`Pa/m`) for Jolt soft-soil contact.
    pub stiffness_pa_per_m: f32,
    /// Continuum vertical damping (`Pa*s/m`) for Jolt soft-soil contact.
    pub damping_pa_s_per_m: f32,
    /// Shear/excavation cut yield threshold (Pa).
    pub cut_threshold_pa: f32,
    /// Reference pressure (Pa) at which soil reaches target compaction.
    pub pack_at_pa: f32,
    /// Static angle of repose (degrees) required to initiate slope flow.
    pub repose_deg: f32,
    /// Dynamic slip angle (degrees) at which flowing soil comes to rest.
    pub slip_deg: f32,
    pub friction_static: f32,
    pub friction_kinetic: f32,
    pub rolling_resistance: f32,
    pub bond_pa: f32,
    pub rgb_hex: u32,
}

impl SoilMaterialSpec {
    /// Slope tangent (`tan(theta)`) for either static repose or active sliding.
    pub fn slope_tan(self, sliding: bool) -> f32 {
        let deg = if sliding {
            self.slip_deg
        } else {
            self.repose_deg
        };
        deg.to_radians().tan()
    }

    /// Compaction- and moisture-adjusted bearing capacity (Pa), matching
    /// `bearing * (0.28 + 0.72 * packed) * (1 - 0.47 * wet)`.
    pub fn bearing_capacity_pa(self, compaction_01: f32, wetness_01: f32) -> f32 {
        let p = compaction_01.clamp(0.0, 1.0);
        let w = wetness_01.clamp(0.0, 1.0);
        self.bearing_p_max_pa * (0.28 + 0.72 * p) * (1.0 - 0.47 * w)
    }

    /// Compaction- and moisture-adjusted normal stiffness (`Pa/m`).
    pub fn effective_stiffness_pa_per_m(self, compaction_01: f32, wetness_01: f32) -> f32 {
        let p = compaction_01.clamp(0.0, 1.0);
        let w = wetness_01.clamp(0.0, 1.0);
        self.stiffness_pa_per_m * (0.35 + 0.65 * p) * (1.0 - 0.35 * w)
    }

    /// Compaction-adjusted normal damping (`Pa*s/m`).
    pub fn effective_damping_pa_s_per_m(self, compaction_01: f32, wetness_01: f32) -> f32 {
        let p = compaction_01.clamp(0.0, 1.0);
        let w = wetness_01.clamp(0.0, 1.0);
        self.damping_pa_s_per_m * (0.60 + 0.40 * p) * (1.0 + 0.25 * w)
    }

    /// Compaction- and moisture-adjusted excavation yield threshold (Pa), matching
    /// `yield_pa * (0.30 + 0.70 * packed^1.25) * (1 - 0.40 * wet)`.
    pub fn cut_resistance_pa(self, compaction_01: f32, wetness_01: f32) -> f32 {
        let p = compaction_01.clamp(0.0, 1.0);
        let w = wetness_01.clamp(0.0, 1.0);
        self.cut_threshold_pa * (0.30 + 0.70 * p.powf(1.25)) * (1.0 - 0.40 * w)
    }

    /// Linear/sRGB-normalized `[r, g, b]` in `0.0..=1.0`.
    pub fn rgb_f32(self) -> [f32; 3] {
        [
            ((self.rgb_hex >> 16) & 0xFF) as f32 / 255.0,
            ((self.rgb_hex >> 8) & 0xFF) as f32 / 255.0,
            (self.rgb_hex & 0xFF) as f32 / 255.0,
        ]
    }
}
