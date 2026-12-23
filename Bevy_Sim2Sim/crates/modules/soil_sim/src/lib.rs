//! Pure-Rust deformable soil grid, sculpting tools, material tables, angle-of-repose
//! flow, and 20-ton test truck driver for the unified Bevy + Jolt world.

pub mod bulldozer;
pub mod error;
pub mod materials;
pub mod station_layout;
pub mod surface;
pub mod truck_driver;

pub use bulldozer::{
    BladeFrame, BulldozerControls, BulldozerCutController, BulldozerCutReport, BulldozerSpec,
    BulldozerState, GpuGrainState, GrainDepositEvent, GrainSpawnOrder,
};
pub use error::SoilSimError;
pub use materials::{
    BEDROCK_BEARING_PA, BEDROCK_DAMPING_PA_S_PER_M, BEDROCK_DENSITY_KG_M3,
    BEDROCK_STIFFNESS_PA_PER_M, SoilMaterial, SoilMaterialSpec, TOPSOIL_BEARING_PA,
    TOPSOIL_DENSITY_KG_M3, TOPSOIL_PACK_AT_PA, TOPSOIL_REPOSE_DEG, TOPSOIL_SLIP_DEG,
    TOPSOIL_SWELL, TOPSOIL_YIELD_PA,
};
pub use station_layout::{
    OVERHANG_MIN_CLEARANCE_Y_M, StationColliderDef, StationColliderGeometry, StationLayerCounts,
    StationLayerKind, StationSpawnPreset, WINDPASS_RIDGE_WAYPOINTS, WINDPASS_SPAWN_PRESETS,
    box_collider_def, classify_station_layer, count_by_layer, load_windpass_static_colliders,
};
pub use surface::{
    DEFAULT_BASE_M, DEFAULT_SUBSOIL_M, DEFAULT_TOPSOIL_M, DirtyChunkBitset, DirtyRect,
    JOLT_HF_BLOCK_ALIGN, SoilColumn, SoilFlowReport, SoilGridParams, TERRAIN_CELL_AREA_M2,
    TERRAIN_CELL_COUNT, TERRAIN_CELL_SIZE_M, TERRAIN_CHUNK_CELLS, TERRAIN_CHUNK_COUNT,
    TERRAIN_CHUNKS_PER_SIDE, TERRAIN_GRID_SIZE, TERRAIN_ORIGIN_M, TERRAIN_WORLD_SIZE_M,
    TerrainChunkMesh, TerrainSurface,
};
pub use truck_driver::{
    HeavyTruckCommand, HeavyTruckDriver, HeavyTruckDriverConfig, HeavyTruckDriverMode,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_table_bearing_and_cut_lookup() {
        let dirt = SoilMaterial::Dirt.spec();
        let sand = SoilMaterial::Sand.spec();
        let clay = SoilMaterial::Clay.spec();
        let gravel = SoilMaterial::Gravel.spec();

        assert_eq!(dirt.bearing_p_max_pa, 410_000.0);
        assert_eq!(sand.bearing_p_max_pa, 350_000.0);
        assert_eq!(clay.bearing_p_max_pa, 400_000.0);
        assert_eq!(gravel.bearing_p_max_pa, 600_000.0);

        // Dry fully compacted bearing equals p_max; loose/wet drops substantially.
        assert!((gravel.bearing_capacity_pa(1.0, 0.0) - 600_000.0).abs() < 1e-2);
        assert!(gravel.bearing_capacity_pa(0.0, 0.0) < gravel.bearing_capacity_pa(1.0, 0.0));
        assert!(sand.bearing_capacity_pa(1.0, 0.5) < sand.bearing_capacity_pa(1.0, 0.0));
        assert!(sand.repose_deg < clay.repose_deg);
        assert!(sand.cut_resistance_pa(1.0, 0.0) < gravel.cut_resistance_pa(1.0, 0.0));
    }

    #[test]
    fn dirty_rect_always_aligns_to_jolt_4_cell_blocks() {
        let cases = [
            (1, 2, 3, 5),
            (0, 0, 1, 1),
            (381, 382, 384, 384),
            (17, 33, 50, 99),
        ];
        for (x0, z0, x1, z1) in cases {
            let r = DirtyRect::align_to_jolt_block(x0, z0, x1, z1).expect("aligned rect");
            assert!(r.is_aligned_4(), "not aligned: {r:?}");
            assert!(r.is_in_bounds(), "out of bounds: {r:?}");
            assert!(r.x <= x0 && r.x + r.w >= x1);
            assert!(r.z <= z0 && r.z + r.h >= z1);
        }
        assert!(DirtyRect::align_to_jolt_block(5, 5, 5, 8).is_none());
    }

    #[test]
    fn sculpt_crater_ramp_trench_and_footprint_heights() {
        let mut s = TerrainSurface::new_flat(SoilMaterial::Dirt);
        let cr = s.sculpt_crater(0.0, 0.0, 2.0, 0.40).expect("crater rect");
        assert!(cr.is_aligned_4() && cr.is_in_bounds());
        assert!(s.sample_height_at(0.0, 0.0) < -0.35);
        assert!(s.sample_height_at(3.0, 0.0).abs() < 1e-4);

        let rm = s
            .sculpt_ramp(4.0, 0.0, 10.0, 0.0, 2.5, 0.90, SoilMaterial::Gravel)
            .expect("ramp rect");
        assert!(rm.is_aligned_4() && rm.is_in_bounds());
        assert!((s.sample_height_at(7.0, 0.0) - 0.45).abs() < 0.06);
        assert!((s.sample_height_at(9.5, 0.0) - 0.825).abs() < 0.08);
        assert_eq!(s.sample_material_at(7.0, 0.0), SoilMaterial::Gravel);

        let tr = s
            .sculpt_trench(-6.0, -4.0, -6.0, 4.0, 1.5, 0.30)
            .expect("trench rect");
        assert!(tr.is_aligned_4() && tr.is_in_bounds());
        assert!(s.sample_height_at(-6.0, 0.0) < -0.25);

        let fp = s
            .stamp_footprint(0.0, 8.0, 1.2, 0.6, 0.35, 180_000.0, 0.04)
            .expect("footprint rect");
        assert!(fp.is_aligned_4() && fp.is_in_bounds());
        let (fx, fz) = TerrainSurface::world_to_cell(0.0, 8.0);
        assert!(s.column(fx, fz).tread_01 > 0.9);
        assert!(s.column(fx, fz).height_m() < -0.01);

        let full = s.reset_yard(SoilMaterial::Sand);
        assert_eq!(full, DirtyRect::FULL);
        assert!(s.sample_height_at(0.0, 0.0).abs() < 1e-5);
        assert_eq!(s.sample_material_at(0.0, 0.0), SoilMaterial::Sand);
    }

    #[test]
    fn angle_of_repose_flow_conserves_volume_and_relaxes_steep_pile() {
        let mut s = TerrainSurface::new_flat(SoilMaterial::Sand);
        let _ = s.deposit_pile(0.0, 0.0, 0.9, 1.4, SoilMaterial::Sand).expect("pile");
        let vol_before = s.total_soil_volume_m3();
        let peak_before = s.sample_height_at(0.0, 0.0);

        let mut total_moved = 0.0;
        for _ in 0..80 {
            let rep = s.step_soil_flow_and_compaction(1.0 / 60.0).expect("flow step");
            for r in &rep.dirty_rects {
                assert!(r.is_aligned_4() && r.is_in_bounds());
            }
            total_moved += rep.moved_volume_m3;
        }
        let vol_after = s.total_soil_volume_m3();
        let peak_after = s.sample_height_at(0.0, 0.0);

        assert!(total_moved > 0.01, "expected steep sand pile to flow");
        assert!(peak_after < peak_before - 0.05, "peak did not slump: {peak_before} -> {peak_after}");
        assert!(
            (vol_after - vol_before).abs() < 1e-3,
            "volume drift: before={vol_before} after={vol_after}"
        );
    }

    #[test]
    fn compaction_and_soil_grid_packing_update_subrect() {
        let mut s = TerrainSurface::new_flat(SoilMaterial::Dirt);
        let _ = s.deposit_pile(2.0, 2.0, 1.0, 0.25, SoilMaterial::Clay);
        let (cx, cz) = TerrainSurface::world_to_cell(2.0, 2.0);
        let p_before = s.column(cx, cz).effective_bearing_pa();

        s.apply_surface_pressure(2.0, 2.0, 0.6, 120_000.0);
        let rep = s.step_soil_flow_and_compaction(0.25).expect("compaction");
        assert!(rep.compacted_cells > 0);
        let p_after = s.column(cx, cz).effective_bearing_pa();
        assert!(p_after > p_before, "expected bearing rise: {p_before} -> {p_after}");

        let mut packed = s.pack_soil_grid_params();
        assert_eq!(packed.max_pressure_pa.len(), TERRAIN_CELL_COUNT);
        let idx = TerrainSurface::cell_index(cx, cz);
        assert!((packed.max_pressure_pa[idx] - p_after).abs() < 1e-2);

        let rect = s.sculpt_crater(2.0, 2.0, 0.5, 0.30).expect("crater");
        s.update_soil_grid_params_rect(rect, &mut packed).expect("update rect");
        assert!((packed.max_pressure_pa[idx] - s.column(cx, cz).effective_bearing_pa()).abs() < 1e-2);
        let sub_h = s.extract_height_subrect(rect).expect("extract heights");
        assert_eq!(sub_h.len(), rect.w * rect.h);
    }

    #[test]
    fn chunk_meshes_share_exact_boundary_seams_and_unit_normals() {
        let s = TerrainSurface::new_playground_yard(SoilMaterial::Dirt);
        let a = s.build_chunk_mesh(4, 5).expect("chunk a");
        let b = s.build_chunk_mesh(5, 5).expect("chunk b");
        assert_eq!(a.positions.len(), 33 * 33);
        assert_eq!(a.indices.len(), 32 * 32 * 6);
        for n in &a.normals {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4);
        }
        // Adjacent chunk edge positions match cleanly without cracks.
        for lz in 0..=32 {
            let va = a.positions[lz * 33 + 32];
            let vb = b.positions[lz * 33];
            assert!((va[1] - vb[1]).abs() < 1e-5);
        }
    }

    #[test]
    fn heavy_truck_driver_ramps_steers_and_brakes() {
        let mut drv = HeavyTruckDriver::new(
            HeavyTruckDriverConfig::default(),
            HeavyTruckDriverMode::TurningArc { steer_rad: 0.20 },
        );
        let c1 = drv.step(0.02, [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
        assert!(c1.ramp_factor_01 < 0.1);
        assert!((c1.front_steer_rad - 0.20).abs() < 1e-5);
        assert!(c1.drive_force_world_n[0] > 0.0);

        let mut last = c1;
        for _ in 0..40 {
            last = drv.step(0.02, [0.0, 0.0, 0.0, 1.0], [0.2, 0.0, 0.0]);
        }
        assert_eq!(last.ramp_factor_01, 1.0);
        assert!((last.drive_force_world_n[0] - 6_800.0).abs() < 1e-1);

        drv.set_mode(HeavyTruckDriverMode::StopAndHold);
        let brake = drv.step(0.02, [0.0, 0.0, 0.0, 1.0], [0.8, 0.0, 0.0]);
        assert!(brake.drive_force_world_n[0] < 0.0);
        assert_eq!(brake.brake_01, 1.0);
    }

    #[test]
    fn dirty_chunk_corner_seam_marks_diagonal_neighbor() {
        let mut bits = DirtyChunkBitset::empty();
        bits.mark_cell(64, 96);
        assert!(bits.is_dirty(2, 3));
        assert!(bits.is_dirty(1, 3));
        assert!(bits.is_dirty(2, 2));
        assert!(bits.is_dirty(1, 2));
        assert_eq!(bits.count(), 4);
    }

    #[test]
    fn station_layout_classifies_layers_and_extracts_real_windpass_glb() {
        let floor = box_collider_def("station", "plaza_slab", [0.0, -0.05, 0.0], [4.0, 0.05, 4.0]);
        let roof = box_collider_def("station", "field_shade", [-7.8, 2.5, 10.0], [1.5, 0.1, 1.5]);
        let high_beam = box_collider_def("station", "source", [0.0, 2.2, 0.0], [2.0, 0.15, 0.2]);
        assert_eq!(floor.layer, StationLayerKind::WalkableFloor);
        assert_eq!(floor.layer.jolt_layer_index(), 0);
        assert_eq!(roof.layer, StationLayerKind::Overhang);
        assert_eq!(roof.layer.jolt_layer_index(), 2);
        assert_eq!(high_beam.layer, StationLayerKind::Overhang);
        assert_eq!(WINDPASS_SPAWN_PRESETS.len(), 4);
        assert_eq!(WINDPASS_SPAWN_PRESETS[0].id, "main_plaza");
        assert_eq!(WINDPASS_SPAWN_PRESETS[1].id, "ramp");
        assert_eq!(WINDPASS_SPAWN_PRESETS[2].id, "platform_steps");
        assert_eq!(WINDPASS_SPAWN_PRESETS[3].id, "earthworks_yard");

        let asset_root = std::path::Path::new(r"S:\Works\Sai_Labs\Bevy_Sim2Sim\assets");
        if asset_root.join("game/arts/environment/models/science_station.glb").exists() {
            let cols = load_windpass_static_colliders(asset_root).expect("load windpass glb");
            let counts = count_by_layer(&cols);
            println!(
                "WINDPASS COLLIDERS: total={} walkable_floor={} overhang={}",
                cols.len(),
                counts.walkable_floor,
                counts.overhang
            );
            assert!(cols.len() > 2000, "expected >2000 static colliders, got {}", cols.len());
            assert!(counts.walkable_floor > 0);
            assert!(counts.overhang > 0);
        }
    }

    #[test]
    fn bulldozer_lift_arm_arc_and_50hz_slow_cut_accumulation() {
        assert_eq!(std::mem::size_of::<GpuGrainState>(), 144);
        assert_eq!(std::mem::size_of::<GrainSpawnOrder>(), 80);

        let spec = BulldozerSpec::default();
        assert_eq!(spec.chassis_mass_kg, 19_170.0);
        assert_eq!(spec.arm_stroke_m, 2.04);
        assert_eq!(spec.blade_width_m, 4.08);

        let mut dz = BulldozerState::spawn_at([0.0, 4.0], 0.0, 0.0, &spec);
        // Differential steering sign check: steer = +1 (left track faster) turns RIGHT (-yaw, +X).
        for _ in 0..25 {
            dz.advance(
                BulldozerControls {
                    drive: 0.5,
                    steer: 1.0,
                    ..Default::default()
                },
                spec.default_dt_s,
                &spec,
            );
        }
        assert!(dz.yaw_rad < -0.05, "steer=+1 must turn right (negative yaw), got {}", dz.yaw_rad);
        assert!(dz.blade_frame(&spec).front_world[0] > 0.05, "front_world must turn toward +X");

        let mut dz = BulldozerState::spawn_at([0.0, 4.0], 0.0, 0.0, &spec);
        // Differential steering sign check: steer = +1 (left track faster) turns RIGHT (-yaw, +X).
        for _ in 0..25 {
            dz.advance(
                BulldozerControls {
                    drive: 0.5,
                    steer: 1.0,
                    ..Default::default()
                },
                spec.default_dt_s,
                &spec,
            );
        }
        assert!(dz.yaw_rad < -0.05, "steer=+1 must turn right (negative yaw), got {}", dz.yaw_rad);
        assert!(dz.blade_frame(&spec).front_world[0] > 0.05, "front_world must turn toward +X");

        let mut dz = BulldozerState::spawn_at([0.0, 4.0], 0.0, 0.0, &spec);
        let h_start = dz.arm_height_m(&spec);
        // 50 Hz drive lower across arm stroke (-16 deg..+25 deg).
        for _ in 0..80 {
            dz.advance(
                BulldozerControls {
                    lift: -1.0,
                    ..Default::default()
                },
                spec.default_dt_s,
                &spec,
            );
        }
        assert!(dz.arm_cmd_rad <= spec.arm_lower_rad + 1e-5);
        assert!(dz.arm_height_m(&spec) < h_start - 0.70);
        assert!(dz.arm_height_m(&spec) < -0.55);

        // Slow 50 x 1.6 mm vertical cut pass (M2 berm heave mode -> exact volume conservation).
        let mut s_berm = TerrainSurface::new_flat(SoilMaterial::Dirt);
        let vol_before = s_berm.total_soil_volume_m3();
        let mut cut_berm = BulldozerCutController::new();
        let mut y = 0.0_f32;
        for _ in 0..50 {
            let prev = BladeFrame {
                edge_world: [0.0, y, 0.0],
                front_world: [0.0, 0.0, -1.0],
                right_world: [1.0, 0.0, 0.0],
                up_world: [0.0, 1.0, 0.0],
                height_m: y,
            };
            y -= 0.0016;
            let curr = BladeFrame {
                edge_world: [0.0, y, 0.0],
                height_m: y,
                ..prev
            };
            let rep = cut_berm.step_cut(&mut s_berm, &prev, &curr, &spec, false, spec.default_dt_s);
            if let Some(r) = rep.dirty_rect {
                assert!(r.is_aligned_4() && r.is_in_bounds());
            }
        }
        let vol_after = s_berm.total_soil_volume_m3();
        let (cx, cz) = TerrainSurface::world_to_cell(0.0, 0.0);
        let cut_depth = -s_berm.height_cell(cx, cz);
        assert!(
            (0.074..=0.082).contains(&cut_depth),
            "expected ~75-80mm berm cut, got {cut_depth:.4}m"
        );
        assert!(
            (vol_after - vol_before).abs() < 1e-4,
            "berm heave violated volume conservation: {vol_before} -> {vol_after}"
        );
        // Forward berm raised above 0.
        let (bx, bz) = TerrainSurface::world_to_cell(0.0, -0.42);
        assert!(s_berm.height_cell(bx, bz) > 0.02, "expected raised forward berm");

        // Same slow 50 x 1.6 mm pass emitting M3 GPU grain spawn orders.
        let mut s_gpu = TerrainSurface::new_flat(SoilMaterial::Sand);
        let mut cut_gpu = BulldozerCutController::new();
        let mut total_orders = 0_usize;
        y = 0.0;
        for _ in 0..50 {
            let prev = BladeFrame {
                edge_world: [0.0, y, 0.0],
                front_world: [0.0, 0.0, -1.0],
                right_world: [1.0, 0.0, 0.0],
                up_world: [0.0, 1.0, 0.0],
                height_m: y,
            };
            y -= 0.0016;
            let curr = BladeFrame {
                edge_world: [0.0, y, 0.0],
                height_m: y,
                ..prev
            };
            let rep = cut_gpu.step_cut(&mut s_gpu, &prev, &curr, &spec, true, spec.default_dt_s);
            total_orders += rep.spawn_orders.len();
        }
        let gpu_cut_depth = -s_gpu.height_cell(cx, cz);
        assert!(total_orders > 0, "expected GPU grain spawn orders");
        assert!(
            (0.072..=0.082).contains(&gpu_cut_depth),
            "expected ~75-80mm GPU cut, got {gpu_cut_depth:.4}m"
        );
    }
}
