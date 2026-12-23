use rendering_minigame::{
    BulldozerVisualPose, CargoVisualEntry, CargoVisualFrame, CargoVisualKind,
    DEFAULT_GRAIN_GPU_CAPACITY, GrainVisualInstance, GrainVisualState, Pose3dYup,
    SoilAndVehiclesVisualPlugin, TERRAIN_CHUNK_VERTEX_COUNT, TERRAIN_CHUNK_VERTS_PER_SIDE,
    TERRAIN_CHUNKS_PER_SIDE, TerrainChunkUpdate, TerrainVisualGrid, TruckVisualPose,
    VehicleVisualFrame,
};

fn valid_chunk(chunk_x: usize, chunk_z: usize) -> TerrainChunkUpdate {
    let mut positions = Vec::with_capacity(TERRAIN_CHUNK_VERTEX_COUNT);
    let mut normals = Vec::with_capacity(TERRAIN_CHUNK_VERTEX_COUNT);
    let mut vertex_colors = Vec::with_capacity(TERRAIN_CHUNK_VERTEX_COUNT);
    for lz in 0..TERRAIN_CHUNK_VERTS_PER_SIDE {
        for lx in 0..TERRAIN_CHUNK_VERTS_PER_SIDE {
            positions.push([lx as f32 * 0.125, 0.0, lz as f32 * 0.125]);
            normals.push([0.0, 1.0, 0.0]);
            vertex_colors.push([0.34, 0.50, 0.24, 1.0]);
        }
    }
    let mut indices = Vec::with_capacity(32 * 32 * 6);
    for lz in 0..32u32 {
        for lx in 0..32u32 {
            let i00 = lz * 33 + lx;
            let i10 = i00 + 1;
            let i01 = i00 + 33;
            let i11 = i01 + 1;
            indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
        }
    }
    TerrainChunkUpdate {
        chunk_x,
        chunk_z,
        positions,
        normals,
        vertex_colors,
        indices,
    }
}

#[test]
fn terrain_chunk_update_validates_bounds_attributes_and_indices() {
    let ok = valid_chunk(0, TERRAIN_CHUNKS_PER_SIDE - 1);
    assert!(ok.validate().is_ok());

    let mut bad_coord = ok.clone();
    bad_coord.chunk_x = TERRAIN_CHUNKS_PER_SIDE;
    assert!(bad_coord.validate().is_err());

    let mut bad_norm = ok.clone();
    bad_norm.normals.pop();
    assert!(bad_norm.validate().is_err());

    let mut bad_idx = ok.clone();
    bad_idx.indices[0] = TERRAIN_CHUNK_VERTEX_COUNT as u32;
    assert!(bad_idx.validate().is_err());

    let mut bad_nan = ok;
    bad_nan.positions[0][1] = f32::NAN;
    assert!(bad_nan.validate().is_err());

    let mut grid = TerrainVisualGrid::default();
    assert!(grid.enabled);
    assert!(grid.srgb_vertex_colors);
    grid.push_chunk_update(valid_chunk(1, 2));
    assert_eq!(grid.pending_len(), 1);
    assert_eq!(grid.drain_pending().len(), 1);
    assert_eq!(grid.pending_len(), 0);
}

#[test]
fn vehicle_cargo_and_m3_grain_contracts_hold() {
    let v = VehicleVisualFrame {
        bulldozer: Some(BulldozerVisualPose::default()),
        truck: Some(TruckVisualPose::default()),
    };
    assert!(v.bulldozer.is_some() && v.truck.is_some());
    assert!(Pose3dYup::default().to_transform().is_some());

    let c = CargoVisualFrame {
        items: vec![
            CargoVisualEntry {
                id: 1,
                kind: CargoVisualKind::Standard,
                half_extents_m: CargoVisualKind::Standard.default_half_extents_m(),
                pose: Pose3dYup::default(),
            },
            CargoVisualEntry {
                id: 2,
                kind: CargoVisualKind::Blue,
                half_extents_m: CargoVisualKind::Blue.default_half_extents_m(),
                pose: Pose3dYup::default(),
            },
            CargoVisualEntry {
                id: 3,
                kind: CargoVisualKind::Red,
                half_extents_m: CargoVisualKind::Red.default_half_extents_m(),
                pose: Pose3dYup::default(),
            },
        ],
    };
    assert_eq!(c.items.len(), 3);

    assert_eq!(std::mem::size_of::<GrainVisualInstance>(), 32);
    let grains = GrainVisualState::default();
    assert_eq!(grains.capacity, DEFAULT_GRAIN_GPU_CAPACITY);
    assert!(!grains.using_gpu_buffer);

    let _plugin: fn() -> SoilAndVehiclesVisualPlugin = || SoilAndVehiclesVisualPlugin;
}
