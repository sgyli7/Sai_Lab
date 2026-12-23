//! Nested multi-rate physics coordinator bridging `World_Macro` (50 Hz) and `World_Micro` (100/200/400 Hz)
//! via zero-copy shared shapes, `MoveKinematic` slerp proxies, exact impulse writeback, and
//! dynamic co-mass cargo promotion (`m_obj <= 5 * m_robot`).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::JoltError;
use crate::world::{
    JoltBodyDesc, JoltBodyId, JoltBodyPose, JoltMassOverride, JoltMotionType, JoltObjectLayer,
    JoltProxyImpulse, JoltShape, JoltWorld, JoltWorldConfig,
};

/// Selectable physics topology matching the unified world architecture plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PhysicsTopology {
    /// Unified single Jolt world (e.g. for calibration / baseline comparison).
    SingleWorld,
    /// Two-world nested multi-rate coupling (`World_Macro` 50 Hz + `World_Micro` 100/200/400 Hz).
    #[default]
    NestedMultiRate,
}

/// Configuration for [`NestedPhysicsCoordinator`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NestedCoordinatorConfig {
    pub topology: PhysicsTopology,
    pub macro_hz: u32,
    pub micro_hz: u32,
    pub macro_worker_threads: u32,
    pub micro_worker_threads: u32,
    /// Objects with `mass_kg <= co_mass_promotion_ratio * robot_mass_kg` qualify for `World_Micro` promotion.
    pub co_mass_promotion_ratio: f32,
}

impl Default for NestedCoordinatorConfig {
    fn default() -> Self {
        Self {
            topology: PhysicsTopology::NestedMultiRate,
            macro_hz: 50,
            micro_hz: 200,
            macro_worker_threads: 2,
            micro_worker_threads: 0,
            co_mass_promotion_ratio: 5.0,
        }
    }
}

impl NestedCoordinatorConfig {
    /// Micro substeps executed per macro step (`>= 1`).
    #[must_use]
    pub fn substeps(&self) -> u32 {
        (self.micro_hz / self.macro_hz.max(1)).max(1)
    }

    /// Macro timestep in seconds (`1 / macro_hz`).
    #[must_use]
    pub fn dt_macro(&self) -> f32 {
        1.0 / (self.macro_hz.max(1) as f32)
    }
}

/// Registered coupling between one dynamic `World_Macro` body and its kinematic `World_Micro` proxy.
#[derive(Clone)]
pub struct MacroProxyLink {
    pub macro_body_id: JoltBodyId,
    pub micro_proxy_id: JoltBodyId,
    pub shape: JoltShape,
    pub last_macro_pose: JoltBodyPose,
}

/// Dynamic near-field cargo body promoted from `World_Macro` into `World_Micro`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromotedCargoRecord {
    pub macro_body_id: JoltBodyId,
    pub micro_body_id: JoltBodyId,
    pub mass_kg: f32,
}

/// Telemetry returned by [`NestedPhysicsCoordinator::step_macro_and_micro`].
#[derive(Debug, Clone, Default)]
pub struct NestedStepReport {
    pub substeps: u32,
    pub dt_macro: f32,
    pub impulses: Vec<JoltProxyImpulse>,
    pub micro_step_total_ms: f64,
    pub promoted_count: usize,
}

/// Coordinates `World_Macro` (50 Hz vehicles/terrain/far props) and `World_Micro` (200 Hz robot + near props).
pub struct NestedPhysicsCoordinator {
    pub config: NestedCoordinatorConfig,
    pub macro_world: JoltWorld,
    pub micro_world: Option<JoltWorld>,
    proxies: Vec<MacroProxyLink>,
    promoted_cargo: Vec<PromotedCargoRecord>,
}

impl NestedPhysicsCoordinator {
    /// Creates macro (and micro when [`PhysicsTopology::NestedMultiRate`]) worlds.
    pub fn new(config: NestedCoordinatorConfig) -> Result<Self, JoltError> {
        let macro_cfg = JoltWorldConfig {
            num_worker_threads: config.macro_worker_threads,
            num_velocity_steps: 10,
            num_position_steps: 2,
            ..JoltWorldConfig::default()
        };
        let macro_world = JoltWorld::new(macro_cfg)?;

        let micro_world = match config.topology {
            PhysicsTopology::SingleWorld => None,
            PhysicsTopology::NestedMultiRate => {
                let micro_cfg = JoltWorldConfig {
                    num_worker_threads: config.micro_worker_threads,
                    num_velocity_steps: 80,
                    num_position_steps: 8,
                    penetration_slop: 0.001,
                    speculative_contact_dist: 0.004,
                    allow_sleeping: false,
                    ..JoltWorldConfig::default()
                };
                Some(JoltWorld::new(micro_cfg)?)
            }
        };

        Ok(Self {
            config,
            macro_world,
            micro_world,
            proxies: Vec::new(),
            promoted_cargo: Vec::new(),
        })
    }

    /// Returns true if an object of mass `object_mass_kg` meets the co-mass threshold
    /// (`object_mass_kg <= co_mass_promotion_ratio * robot_mass_kg`) to simulate inside `World_Micro`.
    #[must_use]
    pub fn should_promote_cargo(&self, object_mass_kg: f32, robot_mass_kg: f32) -> bool {
        object_mass_kg.is_finite()
            && robot_mass_kg.is_finite()
            && object_mass_kg > 0.0
            && robot_mass_kg > 0.0
            && object_mass_kg <= self.config.co_mass_promotion_ratio * robot_mass_kg
    }

    /// Registers a kinematic proxy inside `World_Micro` sharing `shared_shape` zero-copy with `macro_body_id`.
    ///
    /// In `SingleWorld` mode, returns `Ok(macro_body_id)` without creating a proxy copy.
    pub fn register_proxy(
        &mut self,
        macro_body_id: JoltBodyId,
        shared_shape: &JoltShape,
        friction: f32,
        restitution: f32,
    ) -> Result<JoltBodyId, JoltError> {
        let init_pose = self.macro_world.body_pose(macro_body_id)?;
        let Some(micro) = self.micro_world.as_mut() else {
            return Ok(macro_body_id);
        };
        let proxy_id = micro.create_proxy(shared_shape, init_pose, friction, restitution)?;
        self.proxies.push(MacroProxyLink {
            macro_body_id,
            micro_proxy_id: proxy_id,
            shape: shared_shape.clone(),
            last_macro_pose: init_pose,
        });
        Ok(proxy_id)
    }

    /// Dynamically promotes a light near-field cargo body (`m_obj <= 5 * m_robot`) into `World_Micro`
    /// while removing its old dynamic duplicate from `World_Macro` so robot interaction stays 1:1 co-solved.
    ///
    /// Heavy bodies exceeding the co-mass ratio stay in `World_Macro` (returns `Ok(None)`) and should
    /// instead be coupled via [`Self::register_proxy`].
    pub fn promote_cargo_to_micro(
        &mut self,
        macro_body_id: JoltBodyId,
        shared_shape: &JoltShape,
        mass_kg: f32,
        robot_mass_kg: f32,
        friction: f32,
        restitution: f32,
    ) -> Result<Option<JoltBodyId>, JoltError> {
        if !self.should_promote_cargo(mass_kg, robot_mass_kg) {
            return Ok(None);
        }
        let pose = self.macro_world.body_pose(macro_body_id)?;
        let (linvel, angvel) = self.macro_world.body_velocity(macro_body_id)?;
        let Some(micro) = self.micro_world.as_mut() else {
            return Ok(Some(macro_body_id));
        };
        let desc = JoltBodyDesc {
            shape: Some(shared_shape.clone()),
            pos: pose.pos,
            rot: pose.rot,
            motion_type: JoltMotionType::Dynamic,
            object_layer: JoltObjectLayer::CargoProp,
            mass_override: JoltMassOverride::ProvideMass { mass_kg },
            friction,
            restitution,
            allow_sleeping: false,
            ..JoltBodyDesc::default()
        };
        let micro_id = micro.create_body(&desc)?;
        micro.set_body_velocity(micro_id, linvel, angvel)?;
        self.macro_world.destroy_body(macro_body_id);
        self.promoted_cargo.push(PromotedCargoRecord {
            macro_body_id,
            micro_body_id: micro_id,
            mass_kg,
        });
        Ok(Some(micro_id))
    }

    /// Returns registered `(macro_body_id, micro_proxy_id)` links.
    #[must_use]
    pub fn proxies(&self) -> &[MacroProxyLink] {
        &self.proxies
    }

    /// Returns all currently promoted near-field cargo records.
    #[must_use]
    pub fn promoted_cargo(&self) -> &[PromotedCargoRecord] {
        &self.promoted_cargo
    }

    /// Returns mutable access to the world that owns robots/articulations (`micro_world` in
    /// `NestedMultiRate` mode, or `macro_world` in `SingleWorld` mode).
    pub fn robot_world_mut(&mut self) -> &mut JoltWorld {
        if let Some(micro) = self.micro_world.as_mut() {
            micro
        } else {
            &mut self.macro_world
        }
    }

    /// Advances `World_Macro` by `dt_macro`, slerps all kinematic proxies in `World_Micro` across
    /// `substeps` micro-steps, and writes exact accumulated reaction impulses back into `World_Macro`.
    pub fn step_macro_and_micro(&mut self, dt_macro: f32) -> Result<NestedStepReport, JoltError> {
        let substeps = self.config.substeps();
        let mut t0_poses = Vec::with_capacity(self.proxies.len());
        let mut macro_ids = Vec::with_capacity(self.proxies.len());
        let mut proxy_ids = Vec::with_capacity(self.proxies.len());
        for link in &self.proxies {
            t0_poses.push(self.macro_world.body_pose(link.macro_body_id)?);
            macro_ids.push(link.macro_body_id);
            proxy_ids.push(link.micro_proxy_id);
        }

        if let Some(micro) = self.micro_world.as_mut() {
            self.macro_world.step(dt_macro, 1)?;
            let mut t1_poses = Vec::with_capacity(self.proxies.len());
            for (link, &mid) in self.proxies.iter_mut().zip(macro_ids.iter()) {
                let p1 = self.macro_world.body_pose(mid)?;
                link.last_macro_pose = p1;
                t1_poses.push(p1);
            }

            let clk0 = Instant::now();
            let impulses = micro.step_nested(&proxy_ids, &t0_poses, &t1_poses, substeps, dt_macro)?;
            let micro_step_total_ms = clk0.elapsed().as_secs_f64() * 1000.0;

            for (imp, &mid) in impulses.iter().zip(macro_ids.iter()) {
                self.macro_world.add_impulse(mid, imp.linear_impulse);
                self.macro_world
                    .add_angular_impulse(mid, imp.angular_impulse);
            }

            Ok(NestedStepReport {
                substeps,
                dt_macro,
                impulses,
                micro_step_total_ms,
                promoted_count: self.promoted_cargo.len(),
            })
        } else {
            let clk0 = Instant::now();
            self.macro_world.step(dt_macro, substeps)?;
            let elapsed_ms = clk0.elapsed().as_secs_f64() * 1000.0;
            Ok(NestedStepReport {
                substeps,
                dt_macro,
                impulses: Vec::new(),
                micro_step_total_ms: elapsed_ms,
                promoted_count: self.promoted_cargo.len(),
            })
        }
    }
}
