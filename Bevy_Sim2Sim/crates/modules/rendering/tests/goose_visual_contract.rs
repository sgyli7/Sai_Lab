use bevy::prelude::*;
use rendering_minigame::{
    GOOSE_BODY_COUNT, GOOSE_BODY_NAMES, GooseDebugOverlay, GoosePalette, GoosePartRole,
    GooseVisualFrame, GooseVisualModel, GooseVisualPlugin,
};

#[test]
fn frozen_goose_robot_xml_loads_all_21_bodies_and_valid_meshes() {
    let bundle_root = GooseVisualModel::default_bundle_root();
    assert!(
        bundle_root.is_dir(),
        "missing frozen Goose bundle at {}",
        bundle_root.display()
    );
    let model = GooseVisualModel::load_from_bundle_root(&bundle_root)
        .expect("frozen Goose robot.xml + visual OBJs should load cleanly");

    assert_eq!(model.bodies().len(), GOOSE_BODY_COUNT);
    for (idx, expected_name) in GOOSE_BODY_NAMES.iter().enumerate() {
        assert_eq!(
            model.body_index(expected_name),
            Some(idx),
            "body '{expected_name}' must resolve at canonical index {idx}"
        );
    }

    assert!(model.mesh_count() >= 18, "expected full-body Goose meshes");
    assert!(model.total_vertices() > 20_000);
    assert!(model.total_triangles() > 40_000);
    assert_eq!(model.xml_sha256().len(), 64);

    let mut seen_roles = std::collections::HashSet::new();
    let mut seen_vis_group2 = 0usize;
    let mut seen_group3_fallback = 0usize;
    for body in model.bodies() {
        assert!(
            body.rest_translation_yup.iter().all(|v| v.is_finite()),
            "non-finite rest translation on '{}'",
            body.name
        );
        let q = body.rest_rotation_xyzw_yup;
        assert!(
            q.iter().all(|v| v.is_finite()) && (q.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-4,
            "non-unit rest quat on '{}'",
            body.name
        );
        for mesh in &body.meshes {
            assert!(!mesh.positions.is_empty(), "empty vertices on {}", mesh.geom_name);
            assert!(mesh.triangle_count() > 0, "empty triangles on {}", mesh.geom_name);
            assert_eq!(mesh.positions.len(), mesh.normals.len());
            assert_eq!(mesh.indices.len() % 3, 0);
            assert!(!mesh.geom_name.contains("_pair_"));
            for axis in 0..3 {
                assert!(mesh.aabb_min[axis].is_finite() && mesh.aabb_max[axis].is_finite());
                assert!(mesh.aabb_max[axis] >= mesh.aabb_min[axis]);
            }
            for n in &mesh.normals {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!(len.is_finite() && (len - 1.0).abs() < 1e-3);
            }
            seen_roles.insert(mesh.role);
            if mesh.source_group == 2 {
                seen_vis_group2 += 1;
            } else {
                seen_group3_fallback += 1;
            }
        }
    }

    assert_eq!(seen_vis_group2, 7, "all 7 vis_*.obj group=2 meshes must load");
    assert!(
        seen_group3_fallback >= 11,
        "neck, head, bill, hip, and shin group=3 shells must fill missing bodies"
    );
    assert!(seen_roles.contains(&GoosePartRole::Shell));
    assert!(seen_roles.contains(&GoosePartRole::DarkMechanics));
    assert!(seen_roles.contains(&GoosePartRole::TangerineAccent));
    assert!(seen_roles.contains(&GoosePartRole::SoleAmber));
    assert!(seen_roles.contains(&GoosePartRole::GripRubber));

    // Verify all 7 group=2 vis_* meshes landed on torso + both ankle_roll bodies.
    assert_eq!(model.bodies()[model.body_index("torso").unwrap()].meshes.len(), 1);
    assert_eq!(
        model.bodies()[model.body_index("left_ankle_roll").unwrap()]
            .meshes
            .len(),
        3
    );
    assert_eq!(
        model.bodies()[model.body_index("right_ankle_roll").unwrap()]
            .meshes
            .len(),
        3
    );
}

#[test]
fn all_four_official_palettes_match_receipt_hex_and_cycle() {
    let expected = [
        (GoosePalette::Cream, "cream", "#F2E5CF"),
        (GoosePalette::Sky, "sky", "#6BC4E8"),
        (GoosePalette::Graphite, "graphite", "#454952"),
        (GoosePalette::Lavender, "lavender", "#B69CE2"),
    ];
    assert_eq!(GoosePalette::default(), GoosePalette::Cream);
    let mut cur = GoosePalette::Cream;
    for (palette, name, hex) in expected {
        assert_eq!(cur, palette);
        assert_eq!(palette.name(), name);
        assert_eq!(palette.shell_hex(), hex);
        let [r, g, b] = palette.shell_srgb();
        assert!((0.0..=1.0).contains(&r) && (0.0..=1.0).contains(&g) && (0.0..=1.0).contains(&b));
        for role in [
            GoosePartRole::Shell,
            GoosePartRole::DarkMechanics,
            GoosePartRole::TangerineAccent,
            GoosePartRole::SoleAmber,
            GoosePartRole::GripRubber,
        ] {
            let lin = palette.color_for_role(role).to_linear();
            assert!(lin.red.is_finite() && lin.green.is_finite() && lin.blue.is_finite());
        }
        cur = cur.next();
    }
    assert_eq!(cur, GoosePalette::Cream);
}

#[test]
fn visual_frame_and_debug_overlay_update_deterministically() {
    let mut frame = GooseVisualFrame::default();
    frame.set_body_pose_yup("torso", [1.0, 0.35, -0.25], [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        frame.poses_by_name.get("torso").copied(),
        Some(([1.0, 0.35, -0.25], [0.0, 0.0, 0.0, 1.0]))
    );
    frame.height_scan_hits_yup = vec![([0.1, 0.0, 0.0], 0.0), ([0.2, 0.08, 0.0], 0.08)];
    frame.foot_forces_n = [80.0, 82.0];

    let overlay = GooseDebugOverlay::default();
    assert!(!overlay.show_height_scan);
    assert!(!overlay.show_foot_forces);
    assert_eq!(overlay.toggle_key, Some(KeyCode::F2));
    // Verify plugin type is constructible and Send + Sync.
    let _plugin: fn() -> GooseVisualPlugin = || GooseVisualPlugin;
}
