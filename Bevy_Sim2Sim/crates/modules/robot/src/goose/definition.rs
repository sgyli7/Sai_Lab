//! Read-only loader for frozen Goose V0.3R3 280 handoff bundles (`light` and `heavy`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::contract::RobotError;
use crate::goose::contract::{V3_JOINT_ORDER, V3_NUM_JOINTS};

/// Frozen Goose hardware payload variant (`light` or `heavy` top plate / payload).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GooseVariant {
    /// Nominal 16.348 kg Goose V0.3R3 280 chassis.
    Light,
    /// Heavy +0.4 kg payload Goose V0.3R3 280 chassis (16.748 kg).
    Heavy,
}

impl GooseVariant {
    /// Directory name under `bundle/sailab/`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Heavy => "heavy",
        }
    }
}

/// Complete specification of one actuated Goose joint loaded from `contract.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GooseJointSpec {
    /// Canonical joint name.
    pub name: String,
    /// Parent body name in the kinematic tree.
    pub parent: String,
    /// World-space pivot coordinates (m) at zero joint configuration (`torso_spawn_pos_m`).
    pub pivot_world_at_zero_m: [f64; 3],
    /// Joint rotation axis expressed in the parent body frame.
    pub axis_parent: [f64; 3],
    /// Mechanical lower and upper joint stops in radians.
    pub range_rad: [f64; 2],
    /// Nominal neutral joint angle in radians.
    pub q_neutral_rad: f64,
    /// Symmetrical policy action center offset (rad).
    pub action_center_rad: f64,
    /// Symmetrical policy action scale (rad).
    pub action_scale_rad: f64,
    /// Actuator proportional gain `kp` (N*m/rad).
    pub kp_nm_rad: f64,
    /// Actuator derivative damping `kd` (N*m*s/rad).
    pub kd_nm_s_rad: f64,
    /// Peak actuator torque limit (N*m).
    pub torque_peak_limit_nm: f64,
    /// Continuous thermal design torque limit (N*m).
    pub continuous_design_limit_nm: f64,
    /// Rated operating speed limit (rad/s).
    pub speed_limit_rad_s: f64,
    /// Unloaded motor speed (rad/s).
    pub no_load_speed_rad_s: f64,
    /// Reflected rotor inertia `armature` (kg*m^2).
    pub armature_kg_m2: f64,
    /// Coulomb dry friction torque (N*m).
    pub frictionloss_nm: f64,
    /// Passive viscous damping (N*m*s/rad).
    pub damping_nm_s_rad: f64,
}

/// Physical mass, center of mass, and inertia tensor of one Goose rigid body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GooseBodySpec {
    /// Body name in `robot.xml`.
    pub name: String,
    /// Body mass in kilograms.
    pub mass_kg: f64,
    /// Center of mass position relative to the body frame origin (m).
    pub com_local_m: [f64; 3],
    /// Symmetric `3x3` inertia tensor at `com_local_m` expressed in body coordinates (`kg*m^2`).
    pub inertia_at_com_body_kg_m2: [[f64; 3]; 3],
    /// World-space position of the body CoM when the robot is spawned in zero pose (m).
    pub centre_world_zero_m: [f64; 3],
}

impl GooseBodySpec {
    /// World-space position of this body's frame origin at zero pose (`centre_world_zero_m - com_local_m`).
    #[must_use]
    pub fn origin_world_zero_m(&self) -> [f64; 3] {
        [
            self.centre_world_zero_m[0] - self.com_local_m[0],
            self.centre_world_zero_m[1] - self.com_local_m[1],
            self.centre_world_zero_m[2] - self.com_local_m[2],
        ]
    }
}

/// Collision exclusion pair between two named Goose bodies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GooseCollisionExclusion {
    /// First body name.
    pub body1: String,
    /// Second body name.
    pub body2: String,
}

/// Read-only Goose V0.3R3 280 plant specification assembled from `contract.json`, `drive.json`, and `mci.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct GooseBundle {
    /// Variant (`light` or `heavy`).
    pub variant: GooseVariant,
    /// Path to the variant directory on disk (used read-only to locate referenced mesh assets).
    pub variant_dir: PathBuf,
    /// Torso world spawn origin (m) at zero pose (`[0, 0, 0.015]`).
    pub torso_spawn_pos_m: [f64; 3],
    /// Ground floor elevation in world Z (m) (`-0.001`).
    pub ground_height_world_m: f64,
    /// `stand_neutral` full `qpos` vector stored in `contract.json`.
    pub stand_neutral_qpos: Vec<f64>,
    /// Ordered list of the 18 driven joints matching `V3_JOINT_ORDER`.
    pub joints: Vec<GooseJointSpec>,
    /// All rigid bodies in the Goose assembly (21 bodies including passive beak linkage).
    pub bodies: Vec<GooseBodySpec>,
    /// Explicit self-collision exclusion pairs from `contract.json`.
    pub collision_exclusions: Vec<GooseCollisionExclusion>,
    /// Relative mesh asset paths (`assets/*.obj`) mapped to expected lowercase SHA-256 digests.
    pub mesh_assets: BTreeMap<String, String>,
    /// Software ankle roll command bound in degrees (`24.0`).
    pub ankle_roll_command_limit_deg: f64,
    /// Mechanical ankle roll stop in degrees (`25.0`).
    pub ankle_roll_hard_limit_deg: f64,
    /// Actual lowercase SHA-256 digest of `contract.json`.
    pub contract_sha256: String,
    /// Contract SHA-256 recorded inside `drive.json`.
    pub drive_contract_sha256: String,
    /// Registered engineering validation status read from `mci.json`.
    pub mci_status: String,
    /// Total assembly mass computed from `mci.json` `whole.mass_kg`.
    pub mci_whole_mass_kg: f64,
}

#[derive(Deserialize)]
struct RawWorldReference {
    ground_height_world_m: f64,
}

#[derive(Deserialize)]
struct RawKeyframes {
    stand_neutral: RawKeyframeEntry,
}

#[derive(Deserialize)]
struct RawKeyframeEntry {
    qpos: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawMeshAssetSpec {
    Digest(String),
    Entry { sha256: String },
}

impl RawMeshAssetSpec {
    fn into_sha256(self) -> String {
        match self {
            Self::Digest(sha256) | Self::Entry { sha256 } => sha256,
        }
    }
}

#[derive(Deserialize)]
struct RawContract {
    torso_spawn_pos_m: [f64; 3],
    world_reference: RawWorldReference,
    keyframes: RawKeyframes,
    joint_order: Vec<String>,
    joints: Vec<GooseJointSpec>,
    bodies: Vec<GooseBodySpec>,
    collision_exclusions: Vec<GooseCollisionExclusion>,
    mesh_assets: BTreeMap<String, RawMeshAssetSpec>,
    ankle_roll_command_limit_deg: f64,
    ankle_roll_hard_limit_deg: f64,
}

#[derive(Deserialize)]
struct RawDrive {
    contract_sha256: String,
    action_order: Vec<String>,
}

#[derive(Deserialize)]
struct RawMciWhole {
    mass_kg: f64,
}

#[derive(Deserialize)]
struct RawMci {
    status: String,
    whole: RawMciWhole,
}

impl GooseBundle {
    /// Loads and cross-verifies `contract.json`, `drive.json`, and `mci.json` from `bundle_root/<variant>`.
    pub fn load_from_bundle_root(
        bundle_root: &Path,
        variant: GooseVariant,
    ) -> Result<Self, RobotError> {
        let variant_dir = bundle_root.join(variant.as_str());
        Self::load_from_variant_dir(&variant_dir, variant)
    }

    /// Loads and cross-verifies `contract.json`, `drive.json`, and `mci.json` from a variant directory.
    pub fn load_from_variant_dir(
        variant_dir: &Path,
        variant: GooseVariant,
    ) -> Result<Self, RobotError> {
        let contract_bytes = read_bytes(&variant_dir.join("contract.json"))?;
        let drive_bytes = read_bytes(&variant_dir.join("drive.json"))?;
        let mci_bytes = read_bytes(&variant_dir.join("mci.json"))?;

        let contract_sha256 = sha256_hex(&contract_bytes);
        let raw_contract: RawContract = serde_json::from_slice(&contract_bytes).map_err(|err| {
            RobotError::Contract(format!(
                "failed to parse {}/contract.json: {err}",
                variant_dir.display()
            ))
        })?;
        let raw_drive: RawDrive = serde_json::from_slice(&drive_bytes).map_err(|err| {
            RobotError::Contract(format!(
                "failed to parse {}/drive.json: {err}",
                variant_dir.display()
            ))
        })?;
        let raw_mci: RawMci = serde_json::from_slice(&mci_bytes).map_err(|err| {
            RobotError::Contract(format!(
                "failed to parse {}/mci.json: {err}",
                variant_dir.display()
            ))
        })?;

        if raw_drive.contract_sha256 != contract_sha256 {
            return Err(RobotError::Contract(format!(
                "drive.json contract_sha256 ({}) mismatches contract.json ({contract_sha256})",
                raw_drive.contract_sha256
            )));
        }

        let expected_order: Vec<&str> = V3_JOINT_ORDER.to_vec();
        let contract_order: Vec<&str> = raw_contract
            .joint_order
            .iter()
            .map(String::as_str)
            .collect();
        let drive_order: Vec<&str> = raw_drive.action_order.iter().map(String::as_str).collect();
        if contract_order != expected_order || drive_order != expected_order {
            return Err(RobotError::Contract(
                "Goose bundle joint_order / action_order does not match V3_JOINT_ORDER".into(),
            ));
        }
        if raw_contract.joints.len() != V3_NUM_JOINTS {
            return Err(RobotError::Contract(format!(
                "expected {V3_NUM_JOINTS} driven joints, found {}",
                raw_contract.joints.len()
            )));
        }
        for (i, j) in raw_contract.joints.iter().enumerate() {
            if j.name != V3_JOINT_ORDER[i] {
                return Err(RobotError::Contract(format!(
                    "joint index {i} named {}, expected {}",
                    j.name, V3_JOINT_ORDER[i]
                )));
            }
        }

        let body_sum: f64 = raw_contract.bodies.iter().map(|b| b.mass_kg).sum();
        if (body_sum - raw_mci.whole.mass_kg).abs() > 1.0e-5 {
            return Err(RobotError::Contract(format!(
                "Goose body mass sum ({body_sum:.6} kg) disagrees with mci.json whole.mass_kg ({:.6} kg)",
                raw_mci.whole.mass_kg
            )));
        }

        let mesh_assets: BTreeMap<String, String> = raw_contract
            .mesh_assets
            .into_iter()
            .map(|(path, spec)| (path, spec.into_sha256()))
            .collect();

        Ok(Self {
            variant,
            variant_dir: variant_dir.to_path_buf(),
            torso_spawn_pos_m: raw_contract.torso_spawn_pos_m,
            ground_height_world_m: raw_contract.world_reference.ground_height_world_m,
            stand_neutral_qpos: raw_contract.keyframes.stand_neutral.qpos,
            joints: raw_contract.joints,
            bodies: raw_contract.bodies,
            collision_exclusions: raw_contract.collision_exclusions,
            mesh_assets,
            ankle_roll_command_limit_deg: raw_contract.ankle_roll_command_limit_deg,
            ankle_roll_hard_limit_deg: raw_contract.ankle_roll_hard_limit_deg,
            contract_sha256,
            drive_contract_sha256: raw_drive.contract_sha256,
            mci_status: raw_mci.status,
            mci_whole_mass_kg: raw_mci.whole.mass_kg,
        })
    }

    /// Total mass (kg) summed across all rigid bodies.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.bodies.iter().map(|b| b.mass_kg).sum()
    }

    /// Looks up a rigid body specification by name.
    #[must_use]
    pub fn body(&self, name: &str) -> Option<&GooseBodySpec> {
        self.bodies.iter().find(|b| b.name == name)
    }

    /// Looks up a driven joint specification by name.
    #[must_use]
    pub fn joint(&self, name: &str) -> Option<&GooseJointSpec> {
        self.joints.iter().find(|j| j.name == name)
    }

    /// Verifies the SHA-256 digest of every referenced mesh asset in `variant_dir` without copying.
    pub fn verify_mesh_asset_hashes(&self) -> Result<usize, RobotError> {
        for (rel_path, expected_hex) in &self.mesh_assets {
            let full_path = self.variant_dir.join(rel_path);
            let bytes = read_bytes(&full_path)?;
            let actual_hex = sha256_hex(&bytes);
            if actual_hex != *expected_hex {
                return Err(RobotError::Contract(format!(
                    "mesh asset SHA-256 mismatch at {}: expected {expected_hex}, got {actual_hex}",
                    full_path.display()
                )));
            }
        }
        Ok(self.mesh_assets.len())
    }
}

/// Resolves the frozen `bundle/sailab` root directory from `GOOSE_HANDOFF_BUNDLE_DIR`
/// or workspace ancestor traversal.
#[must_use]
pub fn default_handoff_bundle_root() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("GOOSE_HANDOFF_BUNDLE_DIR") {
        let candidate = PathBuf::from(explicit);
        if candidate.join("light/contract.json").is_file() {
            return Some(candidate);
        }
    }
    let rel = Path::new("artifacts/goose_v03r3_280_handoff_20261130/bundle/sailab");
    let nested = Path::new("Bevy_Sim2Sim").join(rel);
    let mut seeds = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        seeds.push(cwd);
    }
    seeds.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));

    for start in seeds {
        let mut cur: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cur {
            for candidate in [dir.join(rel), dir.join(&nested)] {
                if candidate.join("light/contract.json").is_file() {
                    return Some(candidate);
                }
            }
            cur = dir.parent();
        }
    }
    None
}

fn read_bytes(path: &Path) -> Result<Vec<u8>, RobotError> {
    fs::read(path)
        .map_err(|err| RobotError::Contract(format!("failed to read {}: {err}", path.display())))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_frozen_light_and_heavy_bundles_when_present() {
        let Some(root) = default_handoff_bundle_root() else {
            return;
        };
        let light = GooseBundle::load_from_bundle_root(&root, GooseVariant::Light)
            .expect("light bundle loads");
        let heavy = GooseBundle::load_from_bundle_root(&root, GooseVariant::Heavy)
            .expect("heavy bundle loads");

        assert_eq!(light.joints.len(), 18);
        assert_eq!(light.bodies.len(), 21);
        assert!((light.total_mass_kg() - 16.347_792).abs() < 1.0e-4);
        assert!((heavy.total_mass_kg() - 16.747_792).abs() < 1.0e-4);
        assert!((light.ground_height_world_m - (-0.001)).abs() < 1.0e-6);
        assert!((light.torso_spawn_pos_m[2] - 0.015).abs() < 1.0e-6);

        let right_hip = light.joint("right_hip_pitch").expect("right_hip_pitch");
        assert!((right_hip.pivot_world_at_zero_m[2] - 0.335_645_48).abs() < 1.0e-5);
        assert_eq!(
            light
                .verify_mesh_asset_hashes()
                .expect("light meshes valid"),
            46
        );
    }
}
