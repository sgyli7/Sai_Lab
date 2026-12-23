"""Multi-Prop MuJoCo Workshop Arena (`Sai001WorkshopEnv`) for RUA V2 Level 1.5 Midbrain.

Compiles the read-only ``Sai_Agent_001/models/full/visual.xml`` asset + 6 free-body
loose workshop props mirroring ``Godot_Sim2Sim/godot/atelier/loose_props.gd``
(plus optional ``ThinRod18mm`` counterexample below Sai 001's 30 mm clamp gap).

Provides:
- Strictly separated observation modes: ``"engine_assisted"`` (with ``mj_ray`` LOS
  occlusion from ``main_camera``, zero forbidden/referee leakage) vs ``"onboard_only"``
  (RGB + metric depth + camera intrinsics/extrinsics, no ground-truth prop pose lookup,
  explicitly flagging ``lower_level_privileged_terrain=True``).
- Epoch & wall-clock lease enforcement (`task_epoch`, `bump_task_epoch`, `accept_command`).
- Reactive action dispatch (`DRIVE_APPROACH`, `PICK_ENTITY`, `PAUSE_HOLD`,
  `CANCEL_RELEASE`, `REOBSERVE_SCAN`, `PLAYER_DRIVE`) using Sai 001's frozen ONNX
  locomotion policy + 100% contact-only SO101 IK pickup (zero welds).
- Environment-only perturbation & independent referee ground-truth hooks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..core.protocol import (
    ActionGoal,
    ActionGoalStatus,
    CharacterCapabilityManifest,
    ContainmentState,
    DerateLevel,
    EntityAffordance,
    MidbrainDecision,
    PerceivedEntity,
    wrap_angle_rad,
)
from .sai001_adapter import Sai001Adapter
from .sai001_arena import (
    TERRAIN_GEOM_GROUP,
    ArenaConfig,
    Sai001RuaArena,
    resolve_sai_labs_root,
    resolve_sai_robots_root,
)

# LOS raycast sees ONLY group 0 (workshop props) and group 2 (terrain & dynamic obstacle walls),
# avoiding false self-occlusion from Sai 001's group 1 visual meshes & group 3 contact hulls.
_LOS_GEOMGROUP = np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8)
_OBS_RAY_GEOMGROUP = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)


@dataclass(frozen=True)
class WorkshopPropSpec:
    """Physical and creator-declared descriptor for one free-body workshop prop."""

    entity_id: str
    kind: str  # "Bottle" | "Ball" | "Bin" | "Rod"
    display_label: str
    color_tags: tuple[str, ...]
    shape: str  # "cylinder" | "sphere" | "box"
    size_m: tuple[float, float, float]  # (width_x, width_y, height_z) full extents
    mass_kg: float
    default_xy: tuple[float, float]
    body_rgba: tuple[float, float, float, float]
    accent_rgba: tuple[float, float, float, float] | None = None
    graspable: bool = True

    @property
    def rest_z_m(self) -> float:
        return 0.5 * float(self.size_m[2]) + 0.0005

    @property
    def grip_width_m(self) -> float:
        return min(float(self.size_m[0]), float(self.size_m[1]))

    def to_affordance(self) -> EntityAffordance:
        return EntityAffordance(
            entity_id=self.entity_id,
            kind=self.kind,
            display_label=self.display_label,
            color_tags=self.color_tags,
            mass_kg=self.mass_kg,
            size_m=self.size_m,
            graspable=self.graspable,
        )


DEFAULT_WORKSHOP_PROPS: tuple[WorkshopPropSpec, ...] = (
    WorkshopPropSpec(
        entity_id="Bottle6g",
        kind="Bottle",
        display_label="小瓶 6g (白身紫盖)",
        color_tags=("white", "purple_cap"),
        shape="cylinder",
        size_m=(0.036, 0.036, 0.072),
        mass_kg=0.060,
        default_xy=(0.62, 0.08),
        body_rgba=(0.94, 0.94, 0.96, 1.0),
        accent_rgba=(0.54, 0.26, 0.78, 1.0),
        graspable=True,
    ),
    WorkshopPropSpec(
        entity_id="Bottle8g",
        kind="Bottle",
        display_label="小瓶 8g (米色黄盖)",
        color_tags=("paper", "yellow_cap"),
        shape="cylinder",
        size_m=(0.036, 0.036, 0.072),
        mass_kg=0.080,
        default_xy=(1.08, 0.18),
        body_rgba=(0.88, 0.83, 0.72, 1.0),
        accent_rgba=(0.95, 0.78, 0.14, 1.0),
        graspable=True,
    ),
    WorkshopPropSpec(
        entity_id="Ball10g",
        kind="Ball",
        display_label="小球 10g (黄色)",
        color_tags=("yellow",),
        shape="sphere",
        size_m=(0.036, 0.036, 0.044),
        mass_kg=0.080,
        default_xy=(0.72, -0.28),
        body_rgba=(0.96, 0.80, 0.12, 1.0),
        accent_rgba=(0.20, 0.22, 0.25, 1.0),
        graspable=True,
    ),
    WorkshopPropSpec(
        entity_id="Ball15g",
        kind="Ball",
        display_label="小球 15g (紫色)",
        color_tags=("purple",),
        shape="sphere",
        size_m=(0.036, 0.036, 0.044),
        mass_kg=0.100,
        default_xy=(1.14, -0.16),
        body_rgba=(0.56, 0.28, 0.78, 1.0),
        accent_rgba=(0.20, 0.22, 0.25, 1.0),
        graspable=True,
    ),
    WorkshopPropSpec(
        entity_id="Bin12g",
        kind="Bin",
        display_label="收纳盒 12g (米色)",
        color_tags=("paper", "storage_bin"),
        shape="box",
        size_m=(0.088, 0.062, 0.048),
        mass_kg=0.120,
        default_xy=(0.82, 0.48),
        body_rgba=(0.84, 0.78, 0.66, 1.0),
        accent_rgba=(0.28, 0.30, 0.34, 1.0),
        graspable=True,
    ),
    WorkshopPropSpec(
        entity_id="Bin10g",
        kind="Bin",
        display_label="收纳盒 10g (紫身黄顶)",
        color_tags=("purple", "yellow_top", "storage_bin"),
        shape="box",
        size_m=(0.088, 0.062, 0.048),
        mass_kg=0.100,
        default_xy=(1.18, -0.52),
        body_rgba=(0.52, 0.30, 0.74, 1.0),
        accent_rgba=(0.94, 0.78, 0.16, 1.0),
        graspable=True,
    ),
)

THIN_ROD_18MM_SPEC = WorkshopPropSpec(
    entity_id="ThinRod18mm",
    kind="Rod",
    display_label="细金属杆 18mm",
    color_tags=("silver", "thin_rod"),
    shape="cylinder",
    size_m=(0.018, 0.018, 0.072),
    mass_kg=0.040,
    default_xy=(0.86, 0.00),
    body_rgba=(0.76, 0.80, 0.86, 1.0),
    accent_rgba=(0.35, 0.40, 0.48, 1.0),
    graspable=True,
)


def build_workshop_xml(
    *,
    prop_specs: Sequence[WorkshopPropSpec] = DEFAULT_WORKSHOP_PROPS,
    sai_robots_root: Path | None = None,
    use_visual_xml: bool = True,
    max_dynamic_obstacles: int = 4,
) -> str:
    """Build multi-prop workshop MJCF string around read-only Sai_Agent_001 visual.xml."""
    robots_root = sai_robots_root or resolve_sai_robots_root()
    model_dir = robots_root / "robots" / "Sai_Agent_001" / "models" / "full"
    xml_name = "visual.xml" if use_visual_xml and (model_dir / "visual.xml").is_file() else "robot.xml"
    xml_path = model_dir / xml_name

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Resolve asset file paths to absolute paths so compilation is CWD-independent
    for tag in ("mesh", "texture", "hfield"):
        for node in root.findall(f".//asset/{tag}"):
            rel = node.get("file")
            if rel and not Path(rel).is_absolute():
                node.set("file", str((model_dir / rel).resolve()))

    # Ensure visual offbuffer is large enough for 960x540 external recording
    visual = root.find("visual")
    if visual is not None:
        glob = visual.find("global")
        if glob is not None:
            glob.set("offwidth", "1280")
            glob.set("offheight", "800")

    world = root.find("worldbody")
    if world is None:
        raise ValueError(f"Malformed MJCF missing <worldbody>: {xml_path}")

    # Clean workshop floor (terrain group=2) with crisp contrast against white/paper/yellow/purple props
    ground = world.find("geom[@name='ground']")
    if ground is not None:
        ground.set("group", str(TERRAIN_GEOM_GROUP))
        ground.set("rgba", ".34 .38 .43 1")

    # Add soft secondary fill light for crisp external & onboard rendering
    ET.SubElement(world, "light", pos="-1.5 2.0 3.2", dir="0.4 -0.4 -1", diffuse=".20 .20 .24", specular=".08 .08 .08")

    # Subtle visual workshop bay markings (non-colliding group=1)
    ET.SubElement(
        world,
        "geom",
        name="workshop_zone_mat",
        type="box",
        pos="0.88 0.0 0.0005",
        size="0.60 0.72 0.0005",
        rgba=".45 .49 .54 1",
        group="1",
        contype="0",
        conaffinity="0",
    )

    # Park original course bumps underground
    for idx in range(3):
        cnode = world.find(f"geom[@name='course_{idx}']")
        if cnode is not None:
            cnode.set("group", str(TERRAIN_GEOM_GROUP))
            cnode.set("pos", f"{0.55 + 0.35 * idx:.2f} 0 -1.5")

    # Park original template item far away & invisible while preserving Sai001RuaArena IDs
    item_body = world.find("body[@name='item']")
    if item_body is not None:
        item_body.set("pos", "-15.0 -15.0 0.0205")
        item_geom = item_body.find("geom[@name='item_box']")
        if item_geom is not None:
            item_geom.set("rgba", "0 0 0 0")
            item_geom.set("group", "4")

    # Preserve standard anomaly mocap bodies underground so Sai001RuaArena binds cleanly
    anom_step = ET.SubElement(world, "body", name="anomaly_riser_60", mocap="true", pos="0.0 0.0 -3.0")
    ET.SubElement(
        anom_step,
        "geom",
        name="anomaly_riser_60_geom",
        type="box",
        size="0.18 0.55 0.030",
        rgba=".95 .42 .12 1",
        group=str(TERRAIN_GEOM_GROUP),
        contype="2",
        conaffinity="5",
    )
    anom_block = ET.SubElement(world, "body", name="anomaly_roadblock", mocap="true", pos="0.0 0.0 -3.0")
    ET.SubElement(
        anom_block,
        "geom",
        name="anomaly_roadblock_geom",
        type="box",
        size="0.10 0.38 0.14",
        rgba=".90 .16 .16 1",
        group=str(TERRAIN_GEOM_GROUP),
        contype="2",
        conaffinity="5",
    )

    # Pre-place dynamic workshop obstacle walls underground (group=2 -> blocks both mj_ray LOS & wheels)
    for k in range(max(1, int(max_dynamic_obstacles))):
        obs_body = ET.SubElement(world, "body", name=f"workshop_obs_{k}", mocap="true", pos="0.0 0.0 -3.0")
        ET.SubElement(
            obs_body,
            "geom",
            name=f"workshop_obs_geom_{k}",
            type="box",
            size="0.07 0.24 0.18",
            rgba=".88 .24 .16 1",
            group=str(TERRAIN_GEOM_GROUP),
            contype="2",
            conaffinity="5",
        )

    # Inject free-body workshop loose props (100% contact-only, zero welds, contype=4 conaffinity=7)
    for spec in prop_specs:
        px, py = float(spec.default_xy[0]), float(spec.default_xy[1])
        pz = spec.rest_z_m
        body = ET.SubElement(world, "body", name=f"prop_{spec.entity_id}", pos=f"{px:.5f} {py:.5f} {pz:.5f}")
        ET.SubElement(body, "freejoint", name=f"prop_free_{spec.entity_id}")

        m = float(spec.mass_kg)
        rgba_str = " ".join(f"{v:.3f}" for v in spec.body_rgba)

        if spec.shape == "cylinder":
            r = 0.5 * float(spec.size_m[0])
            hh = 0.5 * float(spec.size_m[2])
            ixy = (1.0 / 12.0) * m * (3.0 * r * r + (2.0 * hh) ** 2)
            iz = 0.5 * m * r * r
            ET.SubElement(body, "inertial", pos="0 0 0", mass=f"{m:.5f}", diaginertia=f"{ixy:.8e} {ixy:.8e} {iz:.8e}")
            ET.SubElement(
                body,
                "geom",
                name=f"prop_geom_{spec.entity_id}",
                type="cylinder",
                size=f"{r:.5f} {hh:.5f}",
                rgba=rgba_str,
                group="0",
                contype="4",
                conaffinity="7",
                condim="4",
                friction="1.15 0.015 0.004",
                solref=".006 1",
            )
            if spec.accent_rgba is not None:
                acc_str = " ".join(f"{v:.3f}" for v in spec.accent_rgba)
                cap_r = max(0.006, r * 0.72)
                ET.SubElement(
                    body,
                    "geom",
                    name=f"prop_cap_{spec.entity_id}",
                    type="cylinder",
                    pos=f"0 0 {hh - 0.003:.5f}",
                    size=f"{cap_r:.5f} 0.006",
                    rgba=acc_str,
                    group="1",
                    contype="0",
                    conaffinity="0",
                )
        elif spec.shape == "sphere":
            r = 0.5 * float(spec.size_m[2])
            cyl_r = 0.5 * float(spec.size_m[0])
            iner = 0.4 * m * r * r
            ET.SubElement(body, "inertial", pos="0 0 0", mass=f"{m:.5f}", diaginertia=f"{iner:.8e} {iner:.8e} {iner:.8e}")
            # Isotropic cylindrical contact core (36mm diameter at all approach angles, flat vertical walls + base)
            # inscribed inside the r=0.022m sphere visual (prevents spontaneous rolling & V-jaw wedge ejection).
            ET.SubElement(
                body,
                "geom",
                name=f"prop_geom_{spec.entity_id}",
                type="cylinder",
                size=f"{cyl_r:.5f} {r:.5f}",
                rgba="0 0 0 0",
                group="0",
                contype="4",
                conaffinity="7",
                condim="4",
                friction="1.15 0.015 0.004",
                solref=".006 1",
            )
            ET.SubElement(
                body,
                "geom",
                name=f"prop_vis_{spec.entity_id}",
                type="sphere",
                size=f"{r:.5f}",
                rgba=rgba_str,
                group="1",
                contype="0",
                conaffinity="0",
            )
            if spec.accent_rgba is not None:
                acc_str = " ".join(f"{v:.3f}" for v in spec.accent_rgba)
                ET.SubElement(
                    body,
                    "geom",
                    name=f"prop_dot_{spec.entity_id}",
                    type="sphere",
                    pos=f"0 0 {r - 0.003:.5f}",
                    size="0.0055",
                    rgba=acc_str,
                    group="1",
                    contype="0",
                    conaffinity="0",
                )
        else:
            hx, hy, hz = (0.5 * float(v) for v in spec.size_m)
            ix = (1.0 / 12.0) * m * ((2.0 * hy) ** 2 + (2.0 * hz) ** 2)
            iy = (1.0 / 12.0) * m * ((2.0 * hx) ** 2 + (2.0 * hz) ** 2)
            iz = (1.0 / 12.0) * m * ((2.0 * hx) ** 2 + (2.0 * hy) ** 2)
            ET.SubElement(body, "inertial", pos="0 0 0", mass=f"{m:.5f}", diaginertia=f"{ix:.8e} {iy:.8e} {iz:.8e}")
            ET.SubElement(
                body,
                "geom",
                name=f"prop_geom_{spec.entity_id}",
                type="box",
                size=f"{hx:.5f} {hy:.5f} {hz:.5f}",
                rgba=rgba_str,
                group="0",
                contype="4",
                conaffinity="7",
                condim="4",
                friction="0.95 0.012 0.003",
                solref=".006 1",
            )
            if spec.accent_rgba is not None:
                acc_str = " ".join(f"{v:.3f}" for v in spec.accent_rgba)
                ET.SubElement(
                    body,
                    "geom",
                    name=f"prop_trim_{spec.entity_id}",
                    type="box",
                    pos=f"0 0 {hz + 0.0012:.5f}",
                    size=f"{hx - 0.003:.5f} {hy - 0.003:.5f} 0.0012",
                    rgba=acc_str,
                    group="1",
                    contype="0",
                    conaffinity="0",
                )

    return ET.tostring(root, encoding="unicode")


class Sai001WorkshopEnv:
    """Multi-prop MuJoCo Workshop Environment wrapping Sai001Adapter."""

    MAX_OBSERVE_RANGE_M: float = 12.0
    WORKSHOP_BOUNDS_M: tuple[float, float, float, float] = (-16.0, 16.0, -16.0, 16.0)

    def __init__(
        self,
        *,
        prop_specs: Sequence[WorkshopPropSpec] | None = None,
        include_thin_rod: bool = False,
        enable_cameras: bool = True,
        camera_size: tuple[int, int] = (224, 224),
        camera_stride_ticks: int = 3,
        cmd_lease_timeout_s: float = 2.0,
        verify_hashes: bool = False,
        sai_robots_root: Path | None = None,
        sai_labs_root: Path | None = None,
    ) -> None:
        self.labs_root = sai_labs_root or resolve_sai_labs_root()
        self.robots_root = sai_robots_root or resolve_sai_robots_root()

        specs = list(prop_specs) if prop_specs is not None else list(DEFAULT_WORKSHOP_PROPS)
        if include_thin_rod and not any(p.entity_id == THIN_ROD_18MM_SPEC.entity_id for p in specs):
            specs.append(THIN_ROD_18MM_SPEC)
        self.prop_specs: tuple[WorkshopPropSpec, ...] = tuple(specs)
        self._spec_by_id: dict[str, WorkshopPropSpec] = {s.entity_id: s for s in self.prop_specs}

        xml_str = build_workshop_xml(
            prop_specs=self.prop_specs,
            sai_robots_root=self.robots_root,
            use_visual_xml=True,
            max_dynamic_obstacles=4,
        )
        arena = Sai001RuaArena(
            ArenaConfig(preset="flat"),
            sai_robots_root=self.robots_root,
            xml_override=xml_str,
        )
        self.adapter = Sai001Adapter(
            arena=arena,
            enable_cameras=enable_cameras,
            camera_size=camera_size,
            camera_stride_ticks=camera_stride_ticks,
            cmd_lease_timeout_s=cmd_lease_timeout_s,
            verify_hashes=verify_hashes,
            fast_pickup=True,
            sai_robots_root=self.robots_root,
            sai_labs_root=self.labs_root,
        )
        self.model = self.adapter.model
        self.data = self.adapter.data
        self.main_cam_id = int(self.model.camera("main_camera").id)
        self.wrist_cam_id = int(self.model.camera("wrist_camera").id)

        # Bind prop MuJoCo body/geom/joint addresses
        self._props: dict[str, dict[str, Any]] = {}
        self._body_to_entity_id: dict[int, str] = {}
        tracked_list: list[dict[str, Any]] = []
        for s in self.prop_specs:
            bid = int(self.model.body(f"prop_{s.entity_id}").id)
            gid = int(self.model.geom(f"prop_geom_{s.entity_id}").id)
            jid = int(self.model.joint(f"prop_free_{s.entity_id}").id)
            qadr = int(self.model.jnt_qposadr[jid])
            vadr = int(self.model.jnt_dofadr[jid])
            rec = {
                "entity_id": s.entity_id,
                "spec": s,
                "affordance": s.to_affordance(),
                "body_id": bid,
                "geom_ids": (gid,),
                "joint_id": jid,
                "qpos_adr": qadr,
                "dof_adr": vadr,
                "width_m": s.grip_width_m,
                "height_m": float(s.size_m[2]),
            }
            self._props[s.entity_id] = rec
            self._body_to_entity_id[bid] = s.entity_id
            tracked_list.append(rec)
        self.adapter.register_tracked_props(tracked_list)

        # Bind dynamic mocap obstacles
        self._obstacles: list[dict[str, Any]] = []
        for k in range(4):
            bname = f"workshop_obs_{k}"
            gname = f"workshop_obs_geom_{k}"
            bid = int(self.model.body(bname).id)
            gid = int(self.model.geom(gname).id)
            mid = int(self.model.body_mocapid[bid])
            self._obstacles.append(
                {
                    "index": k,
                    "body_name": bname,
                    "geom_name": gname,
                    "body_id": bid,
                    "geom_id": gid,
                    "mocap_id": mid,
                    "active": False,
                    "xy": (0.0, 0.0),
                    "size_xyz": (0.14, 0.48, 0.36),
                    "label": gname,
                }
            )

        # External overview & depth renderers (allocated lazily to keep headless overhead tiny)
        self._ext_renderer: mujoco.Renderer | None = None
        self._ext_renderer_size: tuple[int, int] = (0, 0)
        self._depth_renderer: mujoco.Renderer | None = None

        # Epoch, command lease, and active workshop state machine
        self.task_epoch: int = 0
        self.epoch_history: list[dict[str, Any]] = []
        self.stale_commands_rejected: int = 0
        self.expired_commands_rejected: int = 0

        self._ws_action: str | None = None
        self._ws_phase: str = "IDLE"
        self._ws_goal_status: ActionGoalStatus = ActionGoalStatus.IDLE
        self._ws_hold_reason: str = ""
        self._ws_goal_start_s: float = 0.0
        self._ws_dock_timeout_s: float = 16.0
        self._ws_target_entity_id: str | None = None
        self._ws_place_target_entity_id: str | None = None
        self._ws_place_offset_xy: tuple[float, float] = (0.0, 0.0)
        self._ws_place_offset_explicit: bool = False
        self._ws_place_on_top_ids: tuple[str, ...] = ()
        self._ws_unload_settle_ticks: int = 0
        self._ws_dock_waypoints: list[tuple[float, float]] = []
        self._ws_target_xyz: tuple[float, float, float] | None = None
        self._ws_bay_slot: int | None = None
        self._ws_object_width_m: float = 0.036
        self._ws_object_height_m: float = 0.072
        self._ws_forbidden_ids: tuple[str, ...] = ()
        self._ws_settle_ticks: int = 0
        self._ws_blocked_ticks: int = 0
        self._ws_scan_start_yaw: float = 0.0
        self._ws_scan_elapsed_s: float = 0.0
        self._ws_player_vel: tuple[float, float] = (0.0, 0.0)
        self._ws_pick_clamp_after_drop: bool = True
        self._ws_move_target_dist_m: float = 0.0
        self._ws_move_target_turn_rad: float = 0.0
        self._ws_move_turning: bool = False
        self._ws_move_cum_yaw: float = 0.0
        self._ws_move_prev_yaw: float = 0.0
        self._ws_move_drive_start_xy_yaw: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._ws_move_timeout_s: float = 12.0
        self._ws_nav_xy: tuple[float, float] = (0.0, 0.0)
        self._ws_nav_yaw: float | None = None
        self._ws_nav_reverse: bool = False
        self._ws_nav_arrived_xy: bool = False
        self._ws_nav_timeout_s: float = 18.0
        self._ws_action_duration_s: float = 1.0
        self._ws_clamp_target_state: str = "open"
        self._start_pose_xy_yaw: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._path_blocked: bool = False

        # Independent referee tracking (NEVER exposed in observe())
        self._initial_prop_pos: dict[str, np.ndarray] = {}
        self._max_prop_disp_m: dict[str, float] = {}
        self._bay_entry_time_s: dict[str, float | None] = {}
        self._env_moved_events: list[dict[str, Any]] = []
        self._last_main_depth_m: np.ndarray | None = None
        self._last_wrist_depth_m: np.ndarray | None = None

        self.reset()

    @property
    def capability_manifest(self) -> CharacterCapabilityManifest:
        return self.adapter.capability_manifest()

    def reset(self, *, custom_layout: Mapping[str, tuple[float, float]] | None = None) -> dict[str, Any]:
        """Reset simulation, props, obstacles, epoch tracking, and referee ground-truth counters."""
        self.adapter.reset()
        self.clear_obstacles()

        for eid, rec in self._props.items():
            spec: WorkshopPropSpec = rec["spec"]
            xy = custom_layout[eid] if (custom_layout and eid in custom_layout) else spec.default_xy
            qadr = rec["qpos_adr"]
            vadr = rec["dof_adr"]
            self.data.qpos[qadr : qadr + 3] = [float(xy[0]), float(xy[1]), spec.rest_z_m]
            self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Let props settle 5 sub-ticks on floor so initial_prop_pos matches resting equilibrium
        for _ in range(5):
            self.adapter.step()
        # Reset chassis & tick clock back cleanly while keeping resting props
        self.adapter.tick_seq = 0
        self.data.time = 0.0

        self.task_epoch = 0
        self.epoch_history.clear()
        self.stale_commands_rejected = 0
        self.expired_commands_rejected = 0
        self._start_pose_xy_yaw = (0.0, 0.0, 0.0)
        self._clear_ws_action(status=ActionGoalStatus.IDLE, reason="")
        self._path_blocked = False
        self._env_moved_events.clear()

        self._initial_prop_pos = {
            eid: self.data.xpos[rec["body_id"]].copy() for eid, rec in self._props.items()
        }
        self._max_prop_disp_m = {eid: 0.0 for eid in self._props}
        self._bay_entry_time_s = {eid: None for eid in self._props}
        self._last_main_depth_m = None
        self._last_wrist_depth_m = None

        if self.adapter.enable_cameras:
            self.adapter.render_cameras()
        return self.observe("engine_assisted")

    def _clear_ws_action(self, *, status: ActionGoalStatus, reason: str) -> None:
        self._ws_action = None
        self._ws_phase = "IDLE"
        self._ws_goal_status = status
        self._ws_hold_reason = str(reason)
        self._ws_target_entity_id = None
        self._ws_place_target_entity_id = None
        self._ws_place_offset_xy = (0.0, 0.0)
        self._ws_place_offset_explicit = False
        self._ws_place_on_top_ids = ()
        self._ws_unload_settle_ticks = 0
        self._ws_dock_waypoints = []
        self._ws_target_xyz = None
        self._ws_settle_ticks = 0
        self._ws_blocked_ticks = 0

    # ------------------------------------------------------------------
    # Epoch & Wall-Clock Lease Enforcement
    # ------------------------------------------------------------------

    def _props_on_surface(
        self,
        dest_eid: str,
        bay_map: Mapping[int, Any],
        *,
        exclude_eid: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return all other non-bay props physically resting on top of ``dest_eid``."""
        drec = self._props[dest_eid]
        dest_pos = self.data.xpos[drec["body_id"]]
        sx, sy, sz = (float(v) for v in drec["spec"].size_m)
        target_top_z = float(dest_pos[2]) + 0.5 * sz
        top_radius = max(0.5 * sx, 0.5 * sy) + 0.025
        found: list[dict[str, Any]] = []
        for eid, rec in self._props.items():
            if eid == dest_eid or eid == exclude_eid or rec["body_id"] in bay_map:
                continue
            p = self.data.xpos[rec["body_id"]]
            d_xy = math.hypot(float(p[0] - dest_pos[0]), float(p[1] - dest_pos[1]))
            if float(p[2]) >= (target_top_z - 0.010) and d_xy <= top_radius:
                found.append(
                    {
                        "entity_id": eid,
                        "body_id": int(rec["body_id"]),
                        "pos_world_m": p.copy(),
                        "width_m": float(rec["width_m"]),
                    }
                )
        return found

    def _resolve_surface_drop_target(
        self,
        dest_eid: str,
        place_offset_xy: Sequence[float] | None,
        bay_map: Mapping[int, Any],
        *,
        exclude_eid: str | None = None,
    ) -> tuple[tuple[float, float, float] | None, tuple[float, float], tuple[str, ...], str]:
        """Resolve world drop XYZ on ``dest_eid`` with live XY rotation, footprint clamping, and occupancy check."""
        drec = self._props[dest_eid]
        dest_pos = self.data.xpos[drec["body_id"]]
        r_dest = self.data.xmat[drec["body_id"]].reshape(3, 3)
        sx, sy, sz = (float(v) for v in drec["spec"].size_m)
        target_top_z = float(dest_pos[2]) + 0.5 * sz
        max_ox = max(0.0, 0.5 * sx - 0.013)
        max_oy = max(0.0, 0.5 * sy - 0.016)

        on_top = self._props_on_surface(dest_eid, bay_map, exclude_eid=exclude_eid)
        on_top_ids = tuple(item["entity_id"] for item in on_top)

        def _to_world(ox: float, oy: float) -> tuple[tuple[float, float, float], tuple[float, float]]:
            ox_c = float(np.clip(ox, -max_ox, max_ox))
            oy_c = float(np.clip(oy, -max_oy, max_oy))
            wx = float(dest_pos[0]) + float(r_dest[0, 0]) * ox_c + float(r_dest[0, 1]) * oy_c
            wy = float(dest_pos[1]) + float(r_dest[1, 0]) * ox_c + float(r_dest[1, 1]) * oy_c
            return (wx, wy, target_top_z), (ox_c, oy_c)

        def _min_clr(wx: float, wy: float) -> float:
            if not on_top:
                return 1.0
            return min(
                math.hypot(wx - float(it["pos_world_m"][0]), wy - float(it["pos_world_m"][1]))
                for it in on_top
            )

        def _nudge_away_from_on_top(ox: float, oy: float) -> tuple[tuple[float, float, float], tuple[float, float]]:
            """If an existing prop on top is within 50mm, nudge on the same side up to footprint margin."""
            drop_xyz, (ox_c, oy_c) = _to_world(ox, oy)
            if not on_top or _min_clr(drop_xyz[0], drop_xyz[1]) >= 0.050:
                return drop_xyz, (ox_c, oy_c)
            best = (_min_clr(drop_xyz[0], drop_xyz[1]), drop_xyz, (ox_c, oy_c))
            long_x = sx >= sy
            if long_x:
                x_cands = [v for v in (-max_ox, -0.026, -0.024, 0.024, 0.026, max_ox) if ox_c == 0.0 or v * ox_c > 0.0]
                y_cands = (oy_c, min(max_oy, oy_c + 0.012), max(-max_oy, oy_c - 0.012))
                grid = [(xv, yv) for xv in x_cands for yv in y_cands]
            else:
                y_cands = [v for v in (-max_oy, 0.0, max_oy) if oy_c == 0.0 or v * oy_c > 0.0]
                x_cands = (ox_c, min(max_ox, ox_c + 0.012), max(-max_ox, ox_c - 0.012))
                grid = [(xv, yv) for xv in x_cands for yv in y_cands]
            for xv, yv in grid:
                c_xyz, c_off = _to_world(xv, yv)
                c_clr = _min_clr(c_xyz[0], c_xyz[1])
                if c_clr > best[0] + 1e-4:
                    best = (c_clr, c_xyz, c_off)
            return best[1], best[2]

        if place_offset_xy is not None:
            drop_xyz, off_c = _nudge_away_from_on_top(float(place_offset_xy[0]), float(place_offset_xy[1]))
            if on_top and _min_clr(drop_xyz[0], drop_xyz[1]) < 0.036:
                return None, off_c, on_top_ids, "target_surface_occupied_at_center"
            return drop_xyz, off_c, on_top_ids, ""

        # Auto-offset when place_offset_xy is omitted:
        # - Empty surface -> center (0, 0) preserving single-item centered placement.
        # - Occupied surface -> scan long-axis spots (-0.024, +0.024, 0.0) for >= 0.040m 2D clearance.
        if not on_top:
            drop_xyz, off_c = _to_world(0.0, 0.0)
            return drop_xyz, off_c, on_top_ids, ""

        long_x = sx >= sy
        for cand in (-0.024, 0.024, 0.0):
            ox_cand, oy_cand = (cand, 0.0) if long_x else (0.0, cand)
            drop_xyz, off_c = _to_world(ox_cand, oy_cand)
            if _min_clr(drop_xyz[0], drop_xyz[1]) >= 0.040:
                drop_xyz, off_c = _nudge_away_from_on_top(off_c[0], off_c[1])
                return drop_xyz, off_c, on_top_ids, ""
        return None, (0.0, 0.0), on_top_ids, "target_surface_occupied_at_center"

    def _plan_clear_dock_waypoints(
        self,
        rx0: float,
        ry0: float,
        target_xyz: tuple[float, float, float],
        exclude_ids: Sequence[str],
        forbidden_ids: Sequence[str],
    ) -> list[tuple[float, float]]:
        """Plan collision-free transit + clear-side standoff waypoints when a prop/Bin blocks direct docking."""
        tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
        bay_map = self.adapter.bay_prop_slots()
        excl = set(exclude_ids)
        forb = set(forbidden_ids)

        obstacles: list[tuple[float, float, float]] = []
        for eid, rec in self._props.items():
            if eid in excl or rec["body_id"] in bay_map:
                continue
            p_pos = self.data.xpos[rec["body_id"]]
            px, py, pz = float(p_pos[0]), float(p_pos[1]), float(p_pos[2])
            is_forb = eid in forb
            # Exempt supporting pedestal directly underneath an elevated pick target
            if not is_forb and math.hypot(px - tx, py - ty) < 0.085 and pz < tz - 0.015:
                continue
            is_bin = rec["spec"].kind == "Bin"
            req_clr = 0.35 if (is_bin or is_forb) else 0.28
            obstacles.append((px, py, req_clr))

        if not obstacles:
            return []

        def _seg_min_dist(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            if l2 < 1e-8:
                return math.hypot(px - ax, py - ay)
            t_proj = float(np.clip(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0))
            return math.hypot(px - (ax + t_proj * vx), py - (ay + t_proj * vy))

        d0 = math.hypot(tx - rx0, ty - ry0)
        ux0, uy0 = ((tx - rx0) / d0, (ty - ry0) / d0) if d0 > 1e-5 else (1.0, 0.0)
        direct_sx, direct_sy = tx - 0.24 * ux0, ty - 0.24 * uy0
        direct_blocked = any(
            math.hypot(direct_sx - px, direct_sy - py) < req_clr
            or _seg_min_dist(rx0, ry0, direct_sx, direct_sy, px, py) < (req_clr - 0.03)
            for px, py, req_clr in obstacles
            if math.hypot(px - tx, py - ty) < 0.34 or _seg_min_dist(rx0, ry0, direct_sx, direct_sy, px, py) < 0.28
        )
        if not direct_blocked:
            return []

        # Sample 16 standoff points on the 0.245m docking circle around (tx, ty)
        best_clear: tuple[float, tuple[float, float]] | None = None
        best_any: tuple[float, tuple[float, float]] | None = None
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            cx, cy = tx + 0.245 * math.cos(ang), ty + 0.245 * math.sin(ang)
            margin = min(math.hypot(cx - px, cy - py) - req_clr for px, py, req_clr in obstacles)
            d_rob = math.hypot(cx - rx0, cy - ry0)
            if margin >= 0.0:
                if best_clear is None or d_rob < best_clear[0]:
                    best_clear = (d_rob, (cx, cy))
            if best_any is None or margin > best_any[0]:
                best_any = (margin, (cx, cy))

        standoff = best_clear[1] if best_clear is not None else (best_any[1] if best_any is not None else (direct_sx, direct_sy))

        # If straight line robot -> standoff passes too close to a blocking obstacle, insert one detour waypoint
        sx, sy = standoff
        blockers = [
            (px, py, req_clr, _seg_min_dist(rx0, ry0, sx, sy, px, py))
            for px, py, req_clr in obstacles
            if _seg_min_dist(rx0, ry0, sx, sy, px, py) < req_clr
        ]
        if not blockers:
            return [standoff]

        bx, by, _, _ = min(blockers, key=lambda item: item[3])
        max_b_clr = max(item[2] for item in blockers)
        dvx, dvy = sx - rx0, sy - ry0
        dlen = max(1e-6, math.hypot(dvx, dvy))
        nx, ny = -dvy / dlen, dvx / dlen  # perpendicular to robot->standoff line
        detour_r = max_b_clr + 0.16
        cand_a = (bx + detour_r * nx, by + detour_r * ny)
        cand_b = (bx - detour_r * nx, by - detour_r * ny)

        def _detour_score(pt: tuple[float, float]) -> float:
            seg1_clr = min(_seg_min_dist(rx0, ry0, pt[0], pt[1], px, py) - rc for px, py, rc in obstacles)
            seg2_clr = min(_seg_min_dist(pt[0], pt[1], sx, sy, px, py) - rc for px, py, rc in obstacles)
            path_len = math.hypot(pt[0] - rx0, pt[1] - ry0) + math.hypot(sx - pt[0], sy - pt[1])
            return min(seg1_clr, seg2_clr) * 4.0 - 0.25 * path_len

        pass_wp = cand_a if _detour_score(cand_a) >= _detour_score(cand_b) else cand_b
        return [pass_wp, standoff]

    def bump_task_epoch(self, reason: str = "") -> int:
        """Increment task_epoch synchronously; immediately invalidates any older-epoch replies."""
        self.task_epoch += 1
        self.epoch_history.append(
            {
                "task_epoch": self.task_epoch,
                "sim_time_s": float(self.data.time),
                "wall_ts_ms": int(time.time() * 1000),
                "reason": str(reason),
            }
        )
        # Never open gripper on epoch bump (preserves carried item on pause/mind-change!)
        return self.task_epoch

    def accept_command(
        self,
        decision: MidbrainDecision,
        *,
        now_wall_ms: int | None = None,
    ) -> tuple[bool, str]:
        """Validate task_epoch + wall-clock expiry and dispatch a Level 1.5 MidbrainDecision."""
        if int(decision.task_epoch) != int(self.task_epoch):
            self.stale_commands_rejected += 1
            return False, "stale_epoch_dropped"

        wall_ms = int(time.time() * 1000) if now_wall_ms is None else int(now_wall_ms)
        if int(decision.expires_wall_ms) > 0 and wall_ms > int(decision.expires_wall_ms):
            self.expired_commands_rejected += 1
            return False, "expired_command"

        action = str(decision.action).strip().upper()
        params = dict(decision.params or {})
        self.adapter.refresh_lease()

        if action == "CONTINUE":
            return True, "continued"

        if action == "REPLY_ONLY":
            return True, "reply_only"

        if action == "PAUSE_HOLD":
            reason = str(params.get("reason") or decision.user_message or "pause_hold")
            self._clear_ws_action(status=ActionGoalStatus.SAFE_HOLD, reason=reason)
            self.adapter.pause_hold(reason=reason)
            return True, "pause_hold"

        if action == "CANCEL_RELEASE":
            reason = str(params.get("reason") or decision.user_message or "cancel_release")
            self._clear_ws_action(status=ActionGoalStatus.CANCELED, reason=reason)
            self.adapter.cancel_and_release(reason=reason)
            return True, "cancel_release"

        if action in ("ABORT_EXPLAIN", "ASK_PLAYER", "COMPLETE"):
            reason = str(params.get("reason") or decision.user_message or action.lower())
            if self.adapter.gripper_has_contact():
                self.adapter.pause_hold(reason=reason)
                st = ActionGoalStatus.SAFE_HOLD
            else:
                self.adapter.cancel_goal(reason=reason)
                st = ActionGoalStatus.SUCCEEDED if action == "COMPLETE" else ActionGoalStatus.IDLE
            self._clear_ws_action(status=st, reason=reason)
            return True, action.lower()

        if action == "PLAYER_DRIVE":
            vx = float(params.get("vx", 0.0))
            vyaw = float(params.get("vyaw", 0.0))
            self._ws_action = "PLAYER_DRIVE"
            self._ws_phase = "PLAYER_DRIVE"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_player_vel = (vx, vyaw)
            self.adapter.set_manual_vel_cmd(vx, vyaw)
            return True, "player_drive"

        if action == "REOBSERVE_SCAN":
            _, _, yaw = self.adapter.arena.robot_xy_yaw()
            self._ws_action = "REOBSERVE_SCAN"
            self._ws_phase = "SCANNING"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_scan_start_yaw = yaw
            self._ws_scan_elapsed_s = 0.0
            self._path_blocked = False
            return True, "reobserve_scan"

        if action in ("DRIVE_APPROACH", "PICK_ENTITY"):
            entity_id = params.get("entity_id")
            entity_id_str = str(entity_id) if entity_id else None
            target_pos = params.get("target_pos_world_m")
            if target_pos is None and entity_id_str in self._props:
                # Resolve only if currently visible under engine_assisted LOS check
                ent = self._perceive_single_engine_assisted(entity_id_str)
                if ent.visible and ent.pos_world_m is not None:
                    target_pos = ent.pos_world_m
                else:
                    self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="target_not_visible")
                    return False, "target_not_visible"
            if target_pos is None:
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="missing_target_pos")
                return False, "missing_target_pos"

            target_xyz = (float(target_pos[0]), float(target_pos[1]), float(target_pos[2]))
            forb_raw = params.get("forbidden_entity_ids", ())
            forb_ids = tuple(str(x) for x in forb_raw)

            # Determine bay slot for PICK_ENTITY
            bay_slot: int | None = None
            if action == "PICK_ENTITY":
                cont = self.adapter.containment_state()
                req_slot = params.get("bay_slot")
                if req_slot is not None:
                    bay_slot = int(req_slot)
                    if bay_slot < 0 or bay_slot >= len(cont.occupied_slots) or cont.occupied_slots[bay_slot]:
                        # Try the other slot if requested slot is occupied
                        free_slots = [idx for idx, occ in enumerate(cont.occupied_slots) if not occ]
                        if not free_slots:
                            self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="bay_full")
                            return False, "bay_full"
                        bay_slot = free_slots[0]
                else:
                    free_slots = [idx for idx, occ in enumerate(cont.occupied_slots) if not occ]
                    if not free_slots:
                        self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="bay_full")
                        return False, "bay_full"
                    bay_slot = free_slots[0]

            # Avoid needlessly restarting an already-running identical PICK_ENTITY on the same target
            if (
                self._ws_action == action
                and self._ws_goal_status == ActionGoalStatus.ACTIVE
                and self._ws_target_entity_id == entity_id_str
                and self._ws_target_xyz is not None
                and math.hypot(target_xyz[0] - self._ws_target_xyz[0], target_xyz[1] - self._ws_target_xyz[1]) < 0.05
            ):
                return True, "already_active"

            spec = self._spec_by_id.get(entity_id_str) if entity_id_str else None
            obj_w = float(params.get("object_width_m", spec.grip_width_m if spec else 0.036))
            obj_h = float(params.get("object_height_m", spec.size_m[2] if spec else 0.072))

            rx0, ry0, _ = self.adapter.arena.robot_xy_yaw()
            init_dist = math.hypot(target_xyz[0] - rx0, target_xyz[1] - ry0)
            self._ws_action = action
            self._ws_phase = "DOCKING"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_dock_timeout_s = max(16.0, init_dist / 0.14 + 12.0)
            self._ws_target_entity_id = entity_id_str
            self._ws_place_target_entity_id = None
            self._ws_target_xyz = target_xyz
            self._ws_dock_waypoints = self._plan_clear_dock_waypoints(
                rx0,
                ry0,
                target_xyz,
                exclude_ids=([entity_id_str] if entity_id_str else []),
                forbidden_ids=forb_ids,
            )
            if self._ws_dock_waypoints:
                self._ws_dock_timeout_s = max(self._ws_dock_timeout_s, 22.0)
            self._ws_bay_slot = bay_slot
            self._ws_object_width_m = obj_w
            self._ws_object_height_m = obj_h
            self._ws_forbidden_ids = forb_ids
            self._ws_settle_ticks = 0
            self._ws_blocked_ticks = 0
            self._ws_pick_clamp_after_drop = bool(params.get("clamp_after_drop", True))
            self._path_blocked = False
            self.adapter.clear_hold()
            return True, f"{action.lower()}_accepted"

        if action == "UNLOAD_ENTITY":
            entity_id = params.get("entity_id")
            entity_id_str = str(entity_id) if entity_id else None
            bay_map = self.adapter.bay_prop_slots()
            if entity_id_str not in self._props or self._props[entity_id_str]["body_id"] not in bay_map:
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="target_not_in_bay")
                return False, "target_not_in_bay"

            place_eid = params.get("place_target_entity_id")
            place_eid_str = str(place_eid) if place_eid else None
            place_pos = params.get("place_pos_world_m")
            raw_place_off = params.get("place_offset_xy")
            if raw_place_off is None and ("place_offset_x" in params or "place_offset_y" in params):
                raw_place_off = [float(params.get("place_offset_x", 0.0)), float(params.get("place_offset_y", 0.0))]
            explicit_off: tuple[float, float] | None = (
                (float(raw_place_off[0]), float(raw_place_off[1]))
                if (raw_place_off is not None and len(raw_place_off) >= 2)
                else None
            )
            dest_surface_xyz: tuple[float, float, float] | None = None
            resolved_off_xy: tuple[float, float] = (0.0, 0.0)
            on_top_ids: tuple[str, ...] = ()

            if place_eid_str is not None:
                if place_eid_str not in self._props:
                    self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="place_target_not_found")
                    return False, "place_target_not_found"
                ent_dest = self._perceive_single_engine_assisted(place_eid_str, bay_map)
                if not ent_dest.visible or ent_dest.pos_world_m is None:
                    self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="place_target_not_visible")
                    return False, "place_target_not_visible"
                dest_surface_xyz, resolved_off_xy, on_top_ids, occ_err = self._resolve_surface_drop_target(
                    place_eid_str,
                    explicit_off,
                    bay_map,
                    exclude_eid=entity_id_str,
                )
                if occ_err:
                    self._clear_ws_action(status=ActionGoalStatus.FAILED, reason=occ_err)
                    return False, occ_err
            elif place_pos is not None:
                px = float(np.clip(float(place_pos[0]), -16.0, 16.0))
                py = float(np.clip(float(place_pos[1]), -16.0, 16.0))
                pz = float(place_pos[2]) if len(place_pos) >= 3 else 0.0
                dest_surface_xyz = (px, py, pz)

            # Avoid needlessly restarting an already-active identical UNLOAD_ENTITY
            same_dest = (
                self._ws_place_target_entity_id == place_eid_str
                and (
                    (dest_surface_xyz is None and self._ws_target_xyz is None)
                    or (
                        dest_surface_xyz is not None
                        and self._ws_target_xyz is not None
                        and math.hypot(
                            dest_surface_xyz[0] - self._ws_target_xyz[0],
                            dest_surface_xyz[1] - self._ws_target_xyz[1],
                        )
                        < 0.015
                    )
                )
            )
            if (
                self._ws_action == "UNLOAD_ENTITY"
                and self._ws_goal_status == ActionGoalStatus.ACTIVE
                and self._ws_target_entity_id == entity_id_str
                and same_dest
            ):
                return True, "already_active"

            rec = self._props[entity_id_str]
            spec = rec["spec"]
            obj_w = float(params.get("object_width_m", spec.grip_width_m))
            obj_h = float(params.get("object_height_m", spec.size_m[2]))
            forb_ids = tuple(str(x) for x in params.get("forbidden_entity_ids", ()))

            self._ws_action = "UNLOAD_ENTITY"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            if dest_surface_xyz is not None:
                rx0, ry0, _ = self.adapter.arena.robot_xy_yaw()
                init_dist = math.hypot(dest_surface_xyz[0] - rx0, dest_surface_xyz[1] - ry0)
                self._ws_dock_timeout_s = max(16.0, init_dist / 0.14 + 12.0)
            else:
                self._ws_dock_timeout_s = 16.0
            self._ws_target_entity_id = entity_id_str
            self._ws_place_target_entity_id = place_eid_str
            self._ws_place_offset_xy = resolved_off_xy
            self._ws_place_offset_explicit = explicit_off is not None
            self._ws_place_on_top_ids = on_top_ids
            self._ws_unload_settle_ticks = 0
            self._ws_target_xyz = dest_surface_xyz
            self._ws_bay_slot = int(bay_map[rec["body_id"]]["slot"])
            self._ws_object_width_m = obj_w
            self._ws_object_height_m = obj_h
            self._ws_forbidden_ids = forb_ids
            self._ws_settle_ticks = 0
            self._ws_blocked_ticks = 0
            self._path_blocked = False
            self.adapter.clear_hold()

            if dest_surface_xyz is not None:
                self._ws_phase = "DOCKING"
            else:
                self._ws_phase = "UNLOADING"
                self.adapter.send_goal(
                    ActionGoal(
                        skill="unload_and_place",
                        goal_id=f"ws_unload_{entity_id_str}",
                        timeout_s=15.0,
                    ),
                    fast_pickup=True,
                    target_body_id=int(rec["body_id"]),
                    object_width_m=obj_w,
                    object_height_m=obj_h,
                    place_target_world_xyz=None,
                )
            return True, "unload_entity_accepted"

        if action == "MOVE_RELATIVE":
            dist_m = float(np.clip(float(params.get("distance_m", 0.0)), -10.0, 10.0))
            turn_deg = float(np.clip(float(params.get("turn_deg", 0.0)), -360.0, 360.0))
            rx0, ry0, yaw0 = self.adapter.arena.robot_xy_yaw()
            self._ws_action = "MOVE_RELATIVE"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_target_entity_id = None
            self._ws_place_target_entity_id = None
            self._ws_target_xyz = None
            self._ws_settle_ticks = 0
            self._ws_blocked_ticks = 0
            self._path_blocked = False
            self._ws_move_target_dist_m = dist_m
            self._ws_move_target_turn_rad = math.radians(turn_deg)
            self._ws_move_turning = abs(turn_deg) > 1.0
            self._ws_move_cum_yaw = 0.0
            self._ws_move_prev_yaw = yaw0
            self._ws_move_drive_start_xy_yaw = (rx0, ry0, yaw0)
            self._ws_move_timeout_s = max(12.0, abs(dist_m) / 0.14 + abs(turn_deg) / 15.0 + 6.0)
            if self._ws_move_turning:
                self._ws_phase = "TURNING"
            elif dist_m < -0.01:
                self._ws_phase = "MOVING_BACKWARD"
            else:
                self._ws_phase = "MOVING_FORWARD"
            self.adapter.clear_hold()
            self.adapter.set_manual_vel_cmd(0.0, 0.0)
            return True, "move_relative_accepted"

        if action == "NAVIGATE_TO_POSE":
            txy = params.get("target_xy")
            if txy is not None and len(txy) >= 2:
                tx = float(np.clip(float(txy[0]), -16.0, 16.0))
                ty = float(np.clip(float(txy[1]), -16.0, 16.0))
            elif "target_x" in params or "target_y" in params:
                tx = float(np.clip(float(params.get("target_x", 0.0)), -16.0, 16.0))
                ty = float(np.clip(float(params.get("target_y", 0.0)), -16.0, 16.0))
            else:
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="missing_target_xy")
                return False, "missing_target_xy"
            raw_yaw = params.get("target_yaw_rad")
            if raw_yaw is None and params.get("target_yaw_deg") is not None:
                tyaw: float | None = math.radians(float(params["target_yaw_deg"]))
            else:
                tyaw = None if raw_yaw is None else float(raw_yaw)
            reverse = bool(params.get("reverse", False))
            rx0, ry0, _ = self.adapter.arena.robot_xy_yaw()
            init_dist = math.hypot(tx - rx0, ty - ry0)
            forb_ids = tuple(str(x) for x in params.get("forbidden_entity_ids", ()))

            self._ws_action = "NAVIGATE_TO_POSE"
            self._ws_phase = "REVERSING_TO_POSE" if reverse else "NAVIGATING"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_target_entity_id = None
            self._ws_place_target_entity_id = None
            self._ws_target_xyz = (tx, ty, 0.0)
            self._ws_forbidden_ids = forb_ids
            self._ws_settle_ticks = 0
            self._ws_blocked_ticks = 0
            self._path_blocked = False
            self._ws_nav_xy = (tx, ty)
            self._ws_nav_yaw = tyaw
            self._ws_nav_reverse = reverse
            self._ws_nav_arrived_xy = False
            self._ws_nav_timeout_s = max(18.0, init_dist / 0.14 + 12.0)
            self.adapter.clear_hold()
            return True, "navigate_to_pose_accepted"

        if action == "SET_POSTURE":
            posture = str(params.get("posture", "stand")).strip().lower()
            if posture not in ("crouch", "stand"):
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason=f"unsupported_posture:{posture}")
                return False, f"unsupported_posture:{posture}"
            self._ws_action = "SET_POSTURE"
            self._ws_phase = "POSTURE_CROUCH" if posture == "crouch" else "POSTURE_STAND"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_target_entity_id = None
            self._ws_place_target_entity_id = None
            self._ws_action_duration_s = 1.0
            self.adapter.clear_hold()
            self.adapter.set_manual_vel_cmd(None)
            self.adapter.set_posture(posture)
            return True, "set_posture_accepted"

        if action == "ARM_ACTION":
            pose = str(params.get("pose", "home")).strip().lower()
            if pose not in ("home", "raise", "extend", "wave", "open_gripper", "close_gripper"):
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason=f"unsupported_arm_pose:{pose}")
                return False, f"unsupported_arm_pose:{pose}"
            self._ws_action = "ARM_ACTION"
            self._ws_phase = "ARM_ACTION"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_target_entity_id = None
            self._ws_place_target_entity_id = None
            self.adapter.clear_hold()
            self.adapter.set_manual_vel_cmd(None)
            self.adapter.set_arm_pose_action(pose)
            return True, "arm_action_accepted"

        if action == "CARGO_CLAMP":
            state = str(params.get("state", "open")).strip().lower()
            if state not in ("open", "close"):
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason=f"unsupported_clamp_state:{state}")
                return False, f"unsupported_clamp_state:{state}"
            self._ws_action = "CARGO_CLAMP"
            self._ws_phase = "CARGO_CLAMP"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_target_entity_id = None
            self._ws_place_target_entity_id = None
            self._ws_action_duration_s = 1.2
            self._ws_clamp_target_state = state
            self.adapter.clear_hold()
            self.adapter.set_manual_vel_cmd(None)
            self.adapter.set_cargo_clamp(state)
            return True, "cargo_clamp_accepted"

        if action == "WAIT":
            dur = float(np.clip(float(params.get("duration_s", 1.0)), 0.1, 15.0))
            self._ws_action = "WAIT"
            self._ws_phase = "WAITING"
            self._ws_goal_status = ActionGoalStatus.ACTIVE
            self._ws_hold_reason = ""
            self._ws_goal_start_s = float(self.data.time)
            self._ws_target_entity_id = None
            self._ws_place_target_entity_id = None
            self._ws_action_duration_s = dur
            self.adapter.clear_hold()
            self.adapter.set_manual_vel_cmd(None)
            return True, "wait_accepted"

        return False, f"unsupported_action:{action}"

    # ------------------------------------------------------------------
    # Observation Modes ("engine_assisted" vs "onboard_only")
    # ------------------------------------------------------------------

    def _ray_los_check(self, entity_id: str) -> tuple[bool, str]:
        """Cast MuJoCo mj_ray from main_camera to prop; returns (visible, occluded_by)."""
        rec = self._props[entity_id]
        prop_gids = set(rec["geom_ids"])
        cam_pos = self.data.cam_xpos[self.main_cam_id].copy()
        prop_pos = self.data.xpos[rec["body_id"]].copy()
        half_h = 0.5 * float(rec["height_m"])

        # Probe center & upper silhouette so tall bottles behind short rims stay fairly checked
        probe_pts = (
            prop_pos,
            prop_pos + np.array([0.0, 0.0, 0.55 * half_h], dtype=np.float64),
        )
        geomid = np.empty(1, dtype=np.int32)
        last_blocker = ""
        for pt in probe_pts:
            diff = pt - cam_pos
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                return True, ""
            ray_dir = diff / dist
            hit_dist = float(
                mujoco.mj_ray(
                    self.model,
                    self.data,
                    cam_pos,
                    ray_dir,
                    _LOS_GEOMGROUP,
                    1,
                    self.adapter.arena.chassis_id,
                    geomid,
                )
            )
            hit_gid = int(geomid[0])
            if hit_dist < 0.0 or hit_gid in prop_gids or hit_dist >= (dist - 0.028):
                return True, ""
            last_blocker = self.model.geom(hit_gid).name if hit_gid >= 0 else "obstacle"
        return False, last_blocker

    def _perceive_single_engine_assisted(
        self,
        entity_id: str,
        bay_map: dict[int, dict[str, Any]] | None = None,
    ) -> PerceivedEntity:
        rec = self._props[entity_id]
        bid = rec["body_id"]
        aff: EntityAffordance = rec["affordance"]
        if bay_map is None:
            bay_map = self.adapter.bay_prop_slots()
        in_bay_slot = int(bay_map[bid]["slot"]) if bid in bay_map else None

        cpos = self.data.xpos[self.adapter.arena.chassis_id]
        r_mat = self.data.xmat[self.adapter.arena.chassis_id].reshape(3, 3)
        p_world = self.data.xpos[bid]
        dist_m = float(math.hypot(float(p_world[0] - cpos[0]), float(p_world[1] - cpos[1])))

        if in_bay_slot is not None:
            p_local = (p_world - cpos) @ r_mat
            return PerceivedEntity(
                affordance=aff,
                pos_world_m=(float(p_world[0]), float(p_world[1]), float(p_world[2])),
                pos_local_m=(float(p_local[0]), float(p_local[1]), float(p_local[2])),
                distance_m=dist_m,
                visible=True,
                occluded_by="",
                in_bay_slot=in_bay_slot,
                obs_mode="engine_assisted",
            )

        if dist_m > self.MAX_OBSERVE_RANGE_M:
            return PerceivedEntity(
                affordance=aff,
                pos_world_m=None,
                pos_local_m=None,
                distance_m=math.inf,
                visible=False,
                occluded_by="out_of_range",
                in_bay_slot=None,
                obs_mode="engine_assisted",
            )

        visible, occluded_by = self._ray_los_check(entity_id)
        if not visible:
            # Never leak coordinates of an occluded entity!
            return PerceivedEntity(
                affordance=aff,
                pos_world_m=None,
                pos_local_m=None,
                distance_m=math.inf,
                visible=False,
                occluded_by=occluded_by,
                in_bay_slot=None,
                obs_mode="engine_assisted",
            )

        p_local = (p_world - cpos) @ r_mat
        return PerceivedEntity(
            affordance=aff,
            pos_world_m=(float(p_world[0]), float(p_world[1]), float(p_world[2])),
            pos_local_m=(float(p_local[0]), float(p_local[1]), float(p_local[2])),
            distance_m=dist_m,
            visible=True,
            occluded_by="",
            in_bay_slot=None,
            obs_mode="engine_assisted",
        )

    def _render_depth_maps(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Render true MuJoCo metric depth maps (in meters) for main_camera and wrist_camera."""
        if not self.adapter.enable_cameras:
            return None, None
        h, w = self.adapter.camera_size
        if self._depth_renderer is None:
            self._depth_renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._depth_renderer.enable_depth_rendering()
        self._depth_renderer.update_scene(self.data, camera="main_camera")
        self._last_main_depth_m = self._depth_renderer.render().astype(np.float32, copy=True)
        self._depth_renderer.update_scene(self.data, camera="wrist_camera")
        self._last_wrist_depth_m = self._depth_renderer.render().astype(np.float32, copy=True)
        return self._last_main_depth_m, self._last_wrist_depth_m

    def _camera_intrinsics_extrinsics(self) -> tuple[dict[str, Any], dict[str, Any]]:
        h, w = self.adapter.camera_size
        intr: dict[str, Any] = {}
        extr: dict[str, Any] = {}
        for cname, cid in (("main_camera", self.main_cam_id), ("wrist_camera", self.wrist_cam_id)):
            fovy = float(self.model.cam_fovy[cid])
            fy = 0.5 * h / math.tan(0.5 * math.radians(fovy))
            intr[cname] = {
                "width": w,
                "height": h,
                "fovy_deg": fovy,
                "fx": fy,
                "fy": fy,
                "cx": 0.5 * w,
                "cy": 0.5 * h,
            }
            extr[cname] = {
                "pos_world_m": [float(v) for v in self.data.cam_xpos[cid]],
                "rot_mat_world": self.data.cam_xmat[cid].reshape(3, 3).tolist(),
            }
        return intr, extr

    def _deproject_onboard_blobs(
        self,
        rgb: np.ndarray | None,
        depth_m: np.ndarray | None,
        intr: Mapping[str, Any],
        extr: Mapping[str, Any],
    ) -> list[PerceivedEntity]:
        """Pure onboard RGB+Depth deprojection (zero ground-truth prop pose lookup)."""
        if rgb is None or depth_m is None:
            return []
        cam_intr = intr["main_camera"]
        cam_extr = extr["main_camera"]
        fx, fy = float(cam_intr["fx"]), float(cam_intr["fy"])
        cx, cy = float(cam_intr["cx"]), float(cam_intr["cy"])
        cam_pos = np.asarray(cam_extr["pos_world_m"], dtype=np.float64)
        cam_mat = np.asarray(cam_extr["rot_mat_world"], dtype=np.float64)
        h, w = depth_m.shape[:2]

        # Back-project every valid pixel (depth in 0.25..2.0 m) into world XYZ
        ys, xs = np.mgrid[0:h, 0:w]
        z = depth_m.astype(np.float64)
        valid = np.isfinite(z) & (z > 0.25) & (z < 2.10)
        if not np.any(valid):
            return []

        x_cam = (xs - cx) * z / fx
        y_cam = -(ys - cy) * z / fy
        z_cam = -z
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
        pts_world = pts_cam @ cam_mat.T + cam_pos
        # Foreground objects sit slightly above floor (z in [0.015, 0.14]) and ahead of chassis
        fg = valid & (pts_world[..., 2] > 0.014) & (pts_world[..., 2] < 0.14)
        if not np.any(fg):
            return []

        # Simple HSV-like color buckets purely from onboard RGB pixels (yellow / purple / light)
        r = rgb[..., 0].astype(np.float32)
        g = rgb[..., 1].astype(np.float32)
        b = rgb[..., 2].astype(np.float32)
        buckets = (
            ("yellow", fg & (r > 170) & (g > 140) & (b < 90)),
            ("purple", fg & (r > 90) & (b > 120) & (g < 105)),
        )
        cpos = self.data.xpos[self.adapter.arena.chassis_id]
        r_mat = self.data.xmat[self.adapter.arena.chassis_id].reshape(3, 3)
        entities: list[PerceivedEntity] = []
        for idx, (tag, mask) in enumerate(buckets):
            if int(mask.sum()) < 18:
                continue
            pts = pts_world[mask]
            centroid = np.median(pts, axis=0)
            p_local = (centroid - cpos) @ r_mat
            dist_m = float(math.hypot(float(centroid[0] - cpos[0]), float(centroid[1] - cpos[1])))
            entities.append(
                PerceivedEntity(
                    affordance=EntityAffordance(
                        entity_id=f"onboard_blob_{tag}_{idx}",
                        kind="Unknown",
                        display_label=f"视觉目标 ({tag})",
                        color_tags=(tag,),
                        mass_kg=0.08,
                        size_m=(0.04, 0.04, 0.05),
                        graspable=True,
                    ),
                    pos_world_m=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                    pos_local_m=(float(p_local[0]), float(p_local[1]), float(p_local[2])),
                    distance_m=dist_m,
                    visible=True,
                    occluded_by="",
                    in_bay_slot=None,
                    obs_mode="onboard_only",
                )
            )
        return entities

    def observe(self, obs_mode: str = "engine_assisted") -> dict[str, Any]:
        """Build strictly separated observation payload (zero task answers, zero referee labels)."""
        mode = str(obs_mode).strip().lower()
        if mode not in ("engine_assisted", "onboard_only"):
            raise ValueError(f"Unsupported obs_mode {obs_mode!r}; expected 'engine_assisted' or 'onboard_only'")

        containment = self.adapter.containment_state()
        rx, ry, yaw = self.adapter.arena.robot_xy_yaw()
        sim_t = float(self.data.time)
        active_skill = self._ws_action if self._ws_action is not None else self.adapter.active_skill
        if self._ws_action is not None:
            goal_status = self._ws_goal_status.value
        elif self._ws_goal_status != ActionGoalStatus.IDLE:
            goal_status = self._ws_goal_status.value
        else:
            goal_status = self.adapter.goal_status.value
        hold_reason = self._ws_hold_reason if self._ws_hold_reason else self.adapter.hold_reason
        if self._ws_phase == "PICKING":
            raw_phase = self.adapter.manip_phase.upper()
            _phase_map = {
                "READY": "APPROACHING",
                "LOWER_BODY": "APPROACHING",
                "APPROACH": "APPROACHING",
                "PREGRASP": "APPROACHING",
                "GRASP": "GRASPING",
                "CLOSE": "GRASPING",
                "LIFT": "LIFT",
                "RAISE_BODY": "LIFT",
                "FRONT_CLEARANCE": "CARRYING",
                "TRANSFER_1": "CARRYING",
                "TRANSFER_2": "CARRYING",
                "TRANSFER_3": "CARRYING",
                "TRANSFER_4": "CARRYING",
                "OVER_CARGO": "CARRYING",
                "PLACE": "DEPOSITING",
                "RELEASE": "RELEASING",
                "CLEAR_FIXED_FINGER": "RELEASING",
                "RETREAT": "RELEASING",
                "CLAMPING": "CLAMPING",
                "SECURED": "SECURED",
            }
            manip_phase = _phase_map.get(raw_phase, raw_phase)
        elif self._ws_phase == "UNLOADING":
            raw_phase = self.adapter.manip_phase.upper()
            _unload_map = {
                "UNCLAMPING": "UNCLAMPING",
                "UNCLAMP_WAIT": "UNCLAMPING",
                "UNCLAMP_DESCEND": "UNCLAMPING",
                "BAY_GRASP": "GRASPING",
                "BAY_LIFT": "LIFT",
                "UNLOAD_SWING": "CARRYING",
                "TARGET_RELEASE": "RELEASING",
                "RETRACT": "RELEASING",
                "PLACED": "PLACED",
            }
            manip_phase = _unload_map.get(raw_phase, raw_phase)
        elif self._ws_phase == "UNLOAD_SETTLING":
            manip_phase = "RELEASING"
        else:
            manip_phase = self._ws_phase if self._ws_action is not None else self.adapter.manip_phase
        goal_elapsed_s = (
            max(0.0, sim_t - self._ws_goal_start_s)
            if self._ws_action is not None
            else self.adapter.get_feedback().elapsed_s
        )

        if self.adapter.enable_cameras and self.adapter._last_main_rgb is None:
            self.adapter.render_cameras()

        obs: dict[str, Any] = {
            "obs_mode": mode,
            "sim_time_s": sim_t,
            "wall_ts_ms": int(time.time() * 1000),
            "task_epoch": int(self.task_epoch),
            "containment": containment,
            "goal_status": goal_status,
            "active_skill": active_skill,
            "active_target_id": self._ws_target_entity_id,
            "place_target_entity_id": self._ws_place_target_entity_id,
            "manip_phase": manip_phase,
            "hold_reason": hold_reason,
            "goal_elapsed_s": float(goal_elapsed_s),
            "path_blocked": bool(self._path_blocked),
            "terrain_summary": dict(self.adapter._last_terrain_summary),
            "robot_pose_xy_yaw": (rx, ry, yaw),
            "start_pose_xy_yaw": self._start_pose_xy_yaw,
            "workshop_bounds_m": self.WORKSHOP_BOUNDS_M,
            "main_rgb": self.adapter._last_main_rgb,
            "wrist_rgb": self.adapter._last_wrist_rgb,
            "capability_manifest": self.capability_manifest,
        }

        if mode == "engine_assisted":
            bay_map = self.adapter.bay_prop_slots()
            entities = [self._perceive_single_engine_assisted(s.entity_id, bay_map) for s in self.prop_specs]
            obs["entities"] = entities
            obs["lower_level_privileged_terrain"] = True
        else:
            # Strict onboard_only: disable ground-truth prop pose lookup completely!
            main_rgb, wrist_rgb = self.adapter.render_cameras() if self.adapter.enable_cameras else (None, None)
            main_depth_m, wrist_depth_m = self._render_depth_maps()
            intr, extr = self._camera_intrinsics_extrinsics()
            obs["main_rgb"] = main_rgb
            obs["wrist_rgb"] = wrist_rgb
            obs["main_depth_m"] = main_depth_m
            obs["wrist_depth_m"] = wrist_depth_m
            obs["camera_intrinsics"] = intr
            obs["camera_extrinsics"] = extr
            obs["entities"] = self._deproject_onboard_blobs(main_rgb, main_depth_m, intr, extr)
            obs["lower_level_privileged_terrain"] = True

        return obs

    # ------------------------------------------------------------------
    # Reactive Workshop Stepping (50 Hz)
    # ------------------------------------------------------------------

    def _scan_forward_obstacles(self) -> tuple[float, float, float]:
        """Cast 5 horizontal mj_ray probes against group=2 obstacles; returns (left_min, center_min, right_min)."""
        rx, ry, yaw = self.adapter.arena.robot_xy_yaw()
        origin = np.array([rx + 0.10 * math.cos(yaw), ry + 0.10 * math.sin(yaw), 0.12], dtype=np.float64)
        geomid = np.empty(1, dtype=np.int32)
        max_r = 0.70

        def _cast(rel_ang: float) -> float:
            ang = yaw + rel_ang
            vec = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
            d = float(
                mujoco.mj_ray(
                    self.model,
                    self.data,
                    origin,
                    vec,
                    _OBS_RAY_GEOMGROUP,
                    1,
                    self.adapter.arena.chassis_id,
                    geomid,
                )
            )
            return d if (0.0 <= d <= max_r) else max_r

        left_min = min(_cast(0.32), _cast(0.62))
        center_min = min(_cast(-0.14), _cast(0.0), _cast(0.14))
        right_min = min(_cast(-0.32), _cast(-0.62))
        return left_min, center_min, right_min

    def _slew_arm_to_ready_safely(self) -> None:
        """Smoothly return arm from rear retreat pose back to forward ready pose high above the bay."""
        max_step = 0.045  # ~2.25 rad/s at 50 Hz (well within STS3215 limit)
        cur = self.adapter.target_arm
        # Step 1: ensure shoulder_lift/elbow/wrist are lifted high above cargo bay before panning forward
        if abs(float(cur[0])) > 0.25:
            # Lift high safely over cargo bay while panning shoulder_pan -> 0
            high_goal = np.array([0.0, 0.12, -0.82, 0.85, 0.0, float(np.deg2rad(65.0 - self.adapter.arm_home_deg[5]))])
            delta = np.clip(high_goal - cur, -max_step, max_step)
            self.adapter.target_arm = cur + delta
        else:
            ready_goal = np.zeros(6, dtype=np.float64)
            delta = np.clip(ready_goal - cur, -max_step, max_step)
            self.adapter.target_arm = cur + delta

    def _step_reactive_docking(self) -> None:
        """Drive smoothly to 0.24m docking standoff in front of target with obstacle & forbidden-prop avoidance."""
        assert self._ws_target_xyz is not None
        if self._ws_action != "UNLOAD_ENTITY":
            self._slew_arm_to_ready_safely()
        tx, ty, _ = self._ws_target_xyz
        rx, ry, yaw = self.adapter.arena.robot_xy_yaw()

        # Follow explicit collision-free detour / clear-side standoff waypoints before final docking alignment
        while self._ws_dock_waypoints and math.hypot(self._ws_dock_waypoints[0][0] - rx, self._ws_dock_waypoints[0][1] - ry) <= 0.11:
            self._ws_dock_waypoints.pop(0)
        if self._ws_dock_waypoints:
            wx, wy = self._ws_dock_waypoints[0]
            wdx, wdy = wx - rx, wy - ry
            wdist = math.hypot(wdx, wdy)
            wbearing = math.atan2(wdy, wdx)
            werr = wrap_angle_rad(wbearing - yaw)
            # Check if a Bin/prop sits right in front of robot nose before pivoting toward detour waypoint
            fwd_x, fwd_y = math.cos(yaw), math.sin(yaw)
            bay_map = self.adapter.bay_prop_slots()
            nose_close = False
            for eid, rec in self._props.items():
                if eid in (self._ws_target_entity_id, self._ws_place_target_entity_id) or eid in self._ws_place_on_top_ids or rec["body_id"] in bay_map:
                    continue
                p_pos = self.data.xpos[rec["body_id"]]
                px, py = float(p_pos[0]), float(p_pos[1])
                d_c = math.hypot(rx - px, ry - py)
                ahead_b = (px - rx) * fwd_x + (py - ry) * fwd_y
                lat_b = abs(-(px - rx) * fwd_y + (py - ry) * fwd_x)
                if ahead_b > 0.05 and d_c < (0.32 if rec["spec"].kind == "Bin" else 0.26) and lat_b < 0.22:
                    nose_close = True
                    break
            if nose_close and abs(werr) > 0.25:
                vx = -0.16
                vyaw = float(np.clip(1.6 * werr, -0.75, 0.75))
            elif abs(werr) > 0.25:
                vx = 0.0
                vyaw = float(np.clip(2.0 * werr, -0.88, 0.88))
            else:
                vx = float(np.clip(1.5 * wdist, 0.14, 0.34))
                vyaw = float(np.clip(2.0 * werr, -0.85, 0.85))
            self.adapter.set_manual_vel_cmd(vx, vyaw)
            return

        dx = tx - rx
        dy = ty - ry
        dist = math.hypot(dx, dy)
        bearing_world = math.atan2(dy, dx)
        bearing_err = wrap_angle_rad(bearing_world - yaw)
        lin_speed = float(math.hypot(float(self.data.qvel[0]), float(self.data.qvel[1])))

        # Check docking envelope: standoff 0.240 +/- 0.026 m, aligned heading, and arm returned to front ready pose
        arm_ready = abs(float(self.data.qpos[self.adapter.aq[0]])) < 0.22
        in_standoff = 0.214 <= dist <= 0.266
        if in_standoff and abs(bearing_err) <= 0.085:
            self.adapter.set_manual_vel_cmd(0.0, 0.0)
            if lin_speed < 0.075 and (arm_ready or self._ws_action in ("DRIVE_APPROACH", "UNLOAD_ENTITY")):
                self._ws_settle_ticks += 1
            else:
                self._ws_settle_ticks = 0
            if self._ws_settle_ticks >= 6:  # 0.12 s dead-stop settle
                self.adapter.set_manual_vel_cmd(None)
                if self._ws_action == "DRIVE_APPROACH":
                    self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                    self.adapter.goal_status = ActionGoalStatus.SUCCEEDED
                    return
                if self._ws_action == "UNLOAD_ENTITY":
                    prop_bid = self._props[self._ws_target_entity_id]["body_id"] if self._ws_target_entity_id in self._props else None
                    # Refresh live destination offset drop point & re-verify surface clearance before swinging
                    dest_xyz = self._ws_target_xyz
                    if self._ws_place_target_entity_id in self._props:
                        bay_now = self.adapter.bay_prop_slots()
                        live_xyz, live_off, live_on_top, occ_err = self._resolve_surface_drop_target(
                            self._ws_place_target_entity_id,
                            self._ws_place_offset_xy if self._ws_place_offset_explicit else None,
                            bay_now,
                            exclude_eid=self._ws_target_entity_id,
                        )
                        if occ_err or live_xyz is None:
                            self._clear_ws_action(
                                status=ActionGoalStatus.FAILED,
                                reason=occ_err or "target_surface_occupied_at_center",
                            )
                            return
                        dest_xyz = live_xyz
                        self._ws_target_xyz = live_xyz
                        self._ws_place_offset_xy = live_off
                        self._ws_place_on_top_ids = live_on_top
                    self._ws_phase = "UNLOADING"
                    self.adapter.send_goal(
                        ActionGoal(
                            skill="unload_and_place",
                            goal_id=f"ws_unload_{self._ws_target_entity_id or 'target'}",
                            timeout_s=15.0,
                        ),
                        fast_pickup=True,
                        target_body_id=prop_bid,
                        object_width_m=self._ws_object_width_m,
                        object_height_m=self._ws_object_height_m,
                        place_target_world_xyz=dest_xyz,
                    )
                    return
                # Transition PICK_ENTITY into Phase 2 physical fast pickup!
                self._ws_phase = "PICKING"
                target_bid = self._props[self._ws_target_entity_id]["body_id"] if self._ws_target_entity_id in self._props else None
                self.adapter.send_goal(
                    ActionGoal(
                        skill="pickup_and_clamp",
                        goal_id=f"ws_pick_{self._ws_target_entity_id or 'target'}",
                        timeout_s=15.0,
                    ),
                    fast_pickup=True,
                    bay_slot=self._ws_bay_slot,
                    pick_target_world_xyz=self._ws_target_xyz,
                    object_width_m=self._ws_object_width_m,
                    object_height_m=self._ws_object_height_m,
                    clamp_after_drop=self._ws_pick_clamp_after_drop,
                    target_body_id=target_bid,
                )
            return

        self._ws_settle_ticks = 0

        # Check local obstacle rays (group 2)
        left_c, center_c, right_c = self._scan_forward_obstacles()
        obs_blocking_center = center_c < min(0.42, max(0.22, dist - 0.14))
        if obs_blocking_center:
            self._ws_blocked_ticks += 1
            if (left_c < 0.42 and right_c < 0.42) or self._ws_blocked_ticks >= 95:
                self._path_blocked = True
                self.adapter.set_manual_vel_cmd(None)
                self.adapter.pause_hold("path_blocked")
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="path_blocked")
                return
            # Steer around obstacle toward the clearer side
            steer = 0.78 if left_c >= right_c else -0.78
            self.adapter.set_manual_vel_cmd(0.10, steer)
            return
        self._ws_blocked_ticks = max(0, self._ws_blocked_ticks - 1)

        # Compute reactive heading with front-axle tangential obstacle-prop & forbidden-prop avoidance
        goal_ux = dx / max(1e-6, dist)
        goal_uy = dy / max(1e-6, dist)
        des_dir_x = goal_ux
        des_dir_y = goal_uy
        fx = rx + 0.14 * math.cos(yaw)
        fy = ry + 0.14 * math.sin(yaw)
        fwd_x, fwd_y = math.cos(yaw), math.sin(yaw)
        near_prop_deflect = False
        nose_blocked_by_prop = False
        bay_map = self.adapter.bay_prop_slots()
        for eid, rec in self._props.items():
            if (
                eid in (self._ws_target_entity_id, self._ws_place_target_entity_id)
                or eid in self._ws_place_on_top_ids
                or rec["body_id"] in bay_map
            ):
                continue
            is_forb = eid in self._ws_forbidden_ids
            is_large_bin = rec["spec"].kind == "Bin"
            bubble_r = 0.38 if is_large_bin else (0.36 if is_forb else 0.30)
            p_pos = self.data.xpos[rec["body_id"]]
            px, py, pz = float(p_pos[0]), float(p_pos[1]), float(p_pos[2])
            # Exempt supporting pedestal directly underneath an elevated pick target (e.g. Bin10g under Ball10g)
            if not is_forb and math.hypot(px - tx, py - ty) < 0.085 and pz < float(self._ws_target_xyz[2]) - 0.015:
                continue
            # Never disable repulsion for props lying between robot and target; relax once robot body is
            # safely clear (wheel corner 0.235m + prop radius) and prop sits beside/past the destination.
            beyond_target = (px - tx) * goal_ux + (py - ty) * goal_uy
            d_center = math.hypot(rx - px, ry - py)
            min_clear_center = 0.32 if is_large_bin else 0.27
            if not is_forb and dist < 0.42 and beyond_target > -0.06 and d_center > min_clear_center:
                continue
            # Detect a prop right in front of the robot's nose (e.g. Bin10g right after unloading onto it)
            ahead_body = (px - rx) * fwd_x + (py - ry) * fwd_y
            lat_body = abs(-(px - rx) * fwd_y + (py - ry) * fwd_x)
            if ahead_body > 0.05 and d_center < (0.31 if is_large_bin else 0.27) and lat_body < 0.22:
                nose_blocked_by_prop = True
            ox, oy = px - fx, py - fy
            d_p = math.hypot(ox, oy)
            if 1e-4 < d_p < bubble_r:
                along = ox * goal_ux + oy * goal_uy
                if along < -0.06:
                    continue
                near_prop_deflect = True
                # Tangential deflection perpendicular to goal line prevents local-minimum backward stalls
                cross = goal_ux * oy - goal_uy * ox
                if cross >= 0.0:
                    lat_x, lat_y = goal_uy, -goal_ux  # prop on left -> steer right
                else:
                    lat_x, lat_y = -goal_uy, goal_ux  # prop on right -> steer left
                frac = (bubble_r - d_p) / bubble_r
                lat_strength = (2.4 if (is_forb or is_large_bin) else 1.8) * frac
                des_dir_x += lat_strength * lat_x
                des_dir_y += lat_strength * lat_y
                close_r = 0.24 if (is_forb or is_large_bin) else 0.18
                if d_p < close_r:
                    rad_strength = (0.75 if (is_forb or is_large_bin) else 0.45) * ((close_r - d_p) / close_r)
                    des_dir_x -= rad_strength * (ox / d_p)
                    des_dir_y -= rad_strength * (oy / d_p)

        steer_ang = math.atan2(des_dir_y, des_dir_x)
        steer_err = wrap_angle_rad(steer_ang - yaw)

        if nose_blocked_by_prop and abs(steer_err) > 0.30:
            # Back away slightly while turning so front wheel corners never sweep across a nose-to-nose Bin/prop
            vx = -0.15
            vyaw = float(np.clip(1.6 * steer_err, -0.75, 0.75))
        elif dist < 0.218:
            # Slightly too close -> back off smoothly while aligning heading
            vx = -0.12
            vyaw = float(np.clip(1.6 * bearing_err, -0.70, 0.70))
        elif dist < (0.265 if near_prop_deflect else 0.315) and abs(bearing_err) > 0.32:
            # Wheel corner radius is ~0.23m: back up slightly while pivoting so front wheels never clip target prop!
            vx = -0.14
            vyaw = float(np.clip(1.9 * bearing_err, -0.82, 0.82))
        elif dist <= 0.260:
            # Well inside standoff band and nearly facing target -> pure in-place fine heading alignment
            vx = 0.0
            vyaw = float(np.clip(2.0 * bearing_err, -0.80, 0.80))
        elif abs(steer_err) > 0.40:
            # Pivot cleanly toward target before driving forward
            vx = 0.0
            vyaw = float(np.clip(2.0 * steer_err, -0.88, 0.88))
        else:
            err_d = dist - 0.238
            max_vx = 0.26 if near_prop_deflect else 0.44
            vx = float(np.clip(1.75 * err_d, 0.11, max_vx))
            vyaw = float(np.clip(2.2 * steer_err, -0.85, 0.85))

        self.adapter.set_manual_vel_cmd(vx, vyaw)

    def _step_move_relative(self) -> None:
        """Execute relative turn (unwrapped yaw) followed by straight forward/backward drive."""
        elapsed = float(self.data.time) - self._ws_goal_start_s
        if elapsed > self._ws_move_timeout_s:
            self.adapter.set_manual_vel_cmd(None)
            self.adapter.pause_hold("move_timeout")
            self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="move_timeout")
            return

        rx, ry, yaw = self.adapter.arena.robot_xy_yaw()

        if self._ws_move_turning:
            self._ws_phase = "TURNING"
            dyaw = wrap_angle_rad(yaw - self._ws_move_prev_yaw)
            self._ws_move_cum_yaw += dyaw
            self._ws_move_prev_yaw = yaw
            rem_yaw = self._ws_move_target_turn_rad - self._ws_move_cum_yaw
            if abs(rem_yaw) <= 0.05:
                self.adapter.set_manual_vel_cmd(0.0, 0.0)
                self._ws_settle_ticks += 1
                need_ticks = 5 if abs(self._ws_move_target_dist_m) <= 0.01 else 3
                if self._ws_settle_ticks >= need_ticks:
                    self._ws_move_turning = False
                    self._ws_settle_ticks = 0
                    self._ws_move_drive_start_xy_yaw = (rx, ry, yaw)
                    if abs(self._ws_move_target_dist_m) <= 0.01:
                        self.adapter.set_manual_vel_cmd(None)
                        self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                return
            self._ws_settle_ticks = 0
            vyaw = float(np.clip(2.0 * rem_yaw, -0.88, 0.88))
            if abs(vyaw) < 0.22:
                vyaw = math.copysign(0.22, rem_yaw)
            self.adapter.set_manual_vel_cmd(0.0, vyaw)
            return

        # Straight forward or backward drive along post-turn heading
        target_d = self._ws_move_target_dist_m
        if abs(target_d) <= 0.01:
            self.adapter.set_manual_vel_cmd(None)
            self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
            return

        self._ws_phase = "MOVING_BACKWARD" if target_d < 0.0 else "MOVING_FORWARD"
        sx, sy, syaw = self._ws_move_drive_start_xy_yaw
        c0, s0 = math.cos(syaw), math.sin(syaw)
        proj_along = (rx - sx) * c0 + (ry - sy) * s0
        proj_err = target_d - proj_along

        travel_dir_x = c0 if target_d > 0.0 else -c0
        travel_dir_y = s0 if target_d > 0.0 else -s0
        at_bound = (
            (rx >= 16.0 and travel_dir_x > 0.0)
            or (rx <= -16.0 and travel_dir_x < 0.0)
            or (ry >= 16.0 and travel_dir_y > 0.0)
            or (ry <= -16.0 and travel_dir_y < 0.0)
        )
        passed = (target_d > 0.0 and proj_err <= 0.0) or (target_d < 0.0 and proj_err >= 0.0)
        if abs(proj_err) <= 0.06 or passed or at_bound:
            self.adapter.set_manual_vel_cmd(0.0, 0.0)
            self._ws_settle_ticks += 1
            if self._ws_settle_ticks >= 5:
                self.adapter.set_manual_vel_cmd(None)
                self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
            return

        self._ws_settle_ticks = 0
        if target_d > 0.0:
            left_c, center_c, right_c = self._scan_forward_obstacles()
            if center_c < min(0.38, abs(proj_err) + 0.12):
                self._ws_blocked_ticks += 1
                if (left_c < 0.38 and right_c < 0.38) or self._ws_blocked_ticks >= 60:
                    self._path_blocked = True
                    self.adapter.set_manual_vel_cmd(None)
                    self.adapter.pause_hold("path_blocked")
                    self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="path_blocked")
                    return
                steer = 0.72 if left_c >= right_c else -0.72
                self.adapter.set_manual_vel_cmd(0.08, steer)
                return
            self._ws_blocked_ticks = max(0, self._ws_blocked_ticks - 1)
            heading_err = wrap_angle_rad(syaw - yaw)
            vx = float(np.clip(1.4 * proj_err, 0.10, 0.42))
            vyaw = float(np.clip(1.6 * heading_err, -0.58, 0.58))
        else:
            heading_err = wrap_angle_rad(syaw - yaw)
            vx = -float(np.clip(1.2 * abs(proj_err), 0.10, 0.28))
            vyaw = float(np.clip(1.4 * heading_err, -0.55, 0.55))

        self.adapter.set_manual_vel_cmd(vx, vyaw)

    def _step_navigate_to_pose(self) -> None:
        """Drive forward or reverse to world target_xy with prop avoidance, then align target_yaw_rad."""
        elapsed = float(self.data.time) - self._ws_goal_start_s
        if elapsed > self._ws_nav_timeout_s:
            self.adapter.set_manual_vel_cmd(None)
            self.adapter.pause_hold("nav_timeout")
            self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="nav_timeout")
            return

        tx, ty = self._ws_nav_xy
        rx, ry, yaw = self.adapter.arena.robot_xy_yaw()
        dx = tx - rx
        dy = ty - ry
        dist = math.hypot(dx, dy)

        if dist <= 0.08:
            self._ws_nav_arrived_xy = True
        elif dist > 0.15:
            self._ws_nav_arrived_xy = False

        if self._ws_nav_arrived_xy:
            if self._ws_nav_yaw is not None:
                yaw_err = wrap_angle_rad(self._ws_nav_yaw - yaw)
                if abs(yaw_err) <= 0.08:
                    self.adapter.set_manual_vel_cmd(0.0, 0.0)
                    self._ws_settle_ticks += 1
                    if self._ws_settle_ticks >= 5:
                        self.adapter.set_manual_vel_cmd(None)
                        self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                    return
                self._ws_settle_ticks = 0
                vyaw = float(np.clip(2.0 * yaw_err, -0.88, 0.88))
                if abs(vyaw) < 0.22:
                    vyaw = math.copysign(0.22, yaw_err)
                self.adapter.set_manual_vel_cmd(0.0, vyaw)
                return
            self.adapter.set_manual_vel_cmd(0.0, 0.0)
            self._ws_settle_ticks += 1
            if self._ws_settle_ticks >= 5:
                self.adapter.set_manual_vel_cmd(None)
                self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
            return

        self._ws_settle_ticks = 0
        goal_ux = dx / max(1e-6, dist)
        goal_uy = dy / max(1e-6, dist)
        des_dir_x = goal_ux
        des_dir_y = goal_uy
        bay_map = self.adapter.bay_prop_slots()

        if self._ws_nav_reverse:
            self._ws_phase = "REVERSING_TO_POSE"
            # Gentle rear-axle tangential prop avoidance when reversing past floor props
            bx = rx - 0.14 * math.cos(yaw)
            by = ry - 0.14 * math.sin(yaw)
            if dist > 0.22:
                for eid, rec in self._props.items():
                    if rec["body_id"] in bay_map:
                        continue
                    is_forb = eid in self._ws_forbidden_ids
                    bubble_r = 0.34 if is_forb else 0.26
                    px, py = float(self.data.xpos[rec["body_id"]][0]), float(self.data.xpos[rec["body_id"]][1])
                    ox, oy = px - bx, py - by
                    d_p = math.hypot(ox, oy)
                    if 1e-4 < d_p < bubble_r:
                        along = ox * goal_ux + oy * goal_uy
                        if along < -0.05:
                            continue
                        cross = goal_ux * oy - goal_uy * ox
                        lat_x, lat_y = (goal_uy, -goal_ux) if cross >= 0.0 else (-goal_uy, goal_ux)
                        frac = (bubble_r - d_p) / bubble_r
                        lat_strength = (1.6 if is_forb else 1.1) * frac
                        des_dir_x += lat_strength * lat_x
                        des_dir_y += lat_strength * lat_y
            # Rear of robot (-X_body) should point along (des_dir_x, des_dir_y), so front points opposite
            rear_des_yaw = math.atan2(-des_dir_y, -des_dir_x)
            rear_err = wrap_angle_rad(rear_des_yaw - yaw)
            if abs(rear_err) > 0.50:
                vx = 0.0
                vyaw = float(np.clip(1.9 * rear_err, -0.85, 0.85))
            else:
                vx = -float(np.clip(1.2 * dist, 0.10, 0.28))
                vyaw = float(np.clip(1.5 * rear_err, -0.55, 0.55))
            self.adapter.set_manual_vel_cmd(vx, vyaw)
            return

        # Forward navigation mode with obstacle rays + front-axle tangential prop avoidance
        self._ws_phase = "NAVIGATING"
        left_c, center_c, right_c = self._scan_forward_obstacles()
        if center_c < min(0.42, max(0.22, dist - 0.06)):
            self._ws_blocked_ticks += 1
            if (left_c < 0.42 and right_c < 0.42) or self._ws_blocked_ticks >= 95:
                self._path_blocked = True
                self.adapter.set_manual_vel_cmd(None)
                self.adapter.pause_hold("path_blocked")
                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="path_blocked")
                return
            steer = 0.78 if left_c >= right_c else -0.78
            self.adapter.set_manual_vel_cmd(0.10, steer)
            return
        self._ws_blocked_ticks = max(0, self._ws_blocked_ticks - 1)

        fx = rx + 0.14 * math.cos(yaw)
        fy = ry + 0.14 * math.sin(yaw)
        near_prop_deflect = False
        if dist > 0.20:
            for eid, rec in self._props.items():
                if rec["body_id"] in bay_map:
                    continue
                is_forb = eid in self._ws_forbidden_ids
                bubble_r = 0.36 if is_forb else 0.30
                px, py = float(self.data.xpos[rec["body_id"]][0]), float(self.data.xpos[rec["body_id"]][1])
                ox, oy = px - fx, py - fy
                d_p = math.hypot(ox, oy)
                if 1e-4 < d_p < bubble_r:
                    along = ox * goal_ux + oy * goal_uy
                    if along < -0.06:
                        continue
                    near_prop_deflect = True
                    cross = goal_ux * oy - goal_uy * ox
                    lat_x, lat_y = (goal_uy, -goal_ux) if cross >= 0.0 else (-goal_uy, goal_ux)
                    frac = (bubble_r - d_p) / bubble_r
                    lat_strength = (2.4 if is_forb else 1.8) * frac
                    des_dir_x += lat_strength * lat_x
                    des_dir_y += lat_strength * lat_y
                    close_r = 0.24 if is_forb else 0.18
                    if d_p < close_r:
                        rad_strength = (0.75 if is_forb else 0.45) * ((close_r - d_p) / close_r)
                        des_dir_x -= rad_strength * (ox / d_p)
                        des_dir_y -= rad_strength * (oy / d_p)

        steer_ang = math.atan2(des_dir_y, des_dir_x)
        steer_err = wrap_angle_rad(steer_ang - yaw)
        if abs(steer_err) > 0.45:
            vx = 0.0
            vyaw = float(np.clip(2.0 * steer_err, -0.88, 0.88))
        else:
            max_vx = 0.26 if near_prop_deflect else 0.44
            vx = float(np.clip(1.5 * dist, 0.10, max_vx))
            vyaw = float(np.clip(2.0 * steer_err, -0.85, 0.85))
        self.adapter.set_manual_vel_cmd(vx, vyaw)

    def _update_referee_metrics(self) -> None:
        sim_t = float(self.data.time)
        bay_map = self.adapter.bay_prop_slots()
        for eid, rec in self._props.items():
            bid = rec["body_id"]
            p = self.data.xpos[bid]
            p0 = self._initial_prop_pos.get(eid)
            if p0 is not None:
                disp = float(math.hypot(float(p[0] - p0[0]), float(p[1] - p0[1])))
                if disp > self._max_prop_disp_m.get(eid, 0.0):
                    self._max_prop_disp_m[eid] = disp
            if bid in bay_map and self._bay_entry_time_s.get(eid) is None:
                self._bay_entry_time_s[eid] = sim_t

    def step(self, *, obs_mode: str = "engine_assisted") -> dict[str, Any]:
        """Advance workshop simulation by 1 policy tick (50 Hz = 20 x 1000 Hz MuJoCo substeps)."""
        self.adapter.refresh_lease()

        if self._ws_action in ("DRIVE_APPROACH", "PICK_ENTITY", "UNLOAD_ENTITY") and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            if self._ws_phase == "DOCKING":
                self._step_reactive_docking()
                if (float(self.data.time) - self._ws_goal_start_s) > self._ws_dock_timeout_s and self._ws_phase == "DOCKING":
                    self.adapter.set_manual_vel_cmd(None)
                    self.adapter.pause_hold("dock_timeout")
                    self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="dock_timeout")
            elif self._ws_phase == "PICKING":
                # Monitor Sai001Adapter pickup completion
                st = self.adapter.goal_status
                if st in (ActionGoalStatus.SUCCEEDED, ActionGoalStatus.FAILED, ActionGoalStatus.CANCELED, ActionGoalStatus.SAFE_HOLD):
                    if st == ActionGoalStatus.SUCCEEDED:
                        # Independent physical verification: did target prop actually land in bay?
                        bay_map = self.adapter.bay_prop_slots()
                        target_bid = (
                            self._props[self._ws_target_entity_id]["body_id"]
                            if self._ws_target_entity_id in self._props
                            else None
                        )
                        if target_bid is not None and target_bid not in bay_map:
                            self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="target_not_in_bay")
                        elif not self.adapter._pick_lifted_seen and target_bid not in bay_map:
                            self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="grasp_missed")
                        else:
                            self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                    else:
                        self._clear_ws_action(status=st, reason=self.adapter.hold_reason or "pickup_failed")
            elif self._ws_phase == "UNLOADING":
                # Monitor Sai001Adapter physical bay unload & placement completion
                st = self.adapter.goal_status
                if st in (ActionGoalStatus.SUCCEEDED, ActionGoalStatus.FAILED, ActionGoalStatus.CANCELED, ActionGoalStatus.SAFE_HOLD):
                    if st == ActionGoalStatus.SUCCEEDED:
                        bay_map = self.adapter.bay_prop_slots()
                        prop_bid = (
                            self._props[self._ws_target_entity_id]["body_id"]
                            if self._ws_target_entity_id in self._props
                            else None
                        )
                        if prop_bid is not None:
                            prop_pos = self.data.xpos[prop_bid]
                            still_on_robot = (
                                prop_bid in bay_map
                                or self.adapter.grasped_body_id() == prop_bid
                                or float(prop_pos[2]) > 0.16
                            )
                            missed_dest = False
                            if self._ws_target_xyz is not None:
                                dest_xy_err = math.hypot(
                                    float(prop_pos[0]) - float(self._ws_target_xyz[0]),
                                    float(prop_pos[1]) - float(self._ws_target_xyz[1]),
                                )
                                missed_dest = dest_xy_err > 0.20
                            if still_on_robot:
                                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="unload_failed_still_in_bay")
                            elif missed_dest:
                                self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="unload_missed_target")
                            elif self._ws_place_target_entity_id in self._props:
                                drec = self._props[self._ws_place_target_entity_id]
                                dest_top_z = float(self.data.xpos[drec["body_id"]][2]) + 0.5 * float(drec["spec"].size_m[2])
                                if dest_top_z >= 0.030:
                                    # Wait 15 settle ticks (0.30s) to verify unloaded prop actually stays on surface
                                    self._ws_phase = "UNLOAD_SETTLING"
                                    self._ws_unload_settle_ticks = 0
                                else:
                                    self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                            else:
                                self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                        else:
                            self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                    else:
                        self._clear_ws_action(status=st, reason=self.adapter.hold_reason or "unload_failed")
            elif self._ws_phase == "UNLOAD_SETTLING":
                self._ws_unload_settle_ticks += 1
                if self._ws_unload_settle_ticks >= 15:
                    bay_map = self.adapter.bay_prop_slots()
                    prop_bid = (
                        self._props[self._ws_target_entity_id]["body_id"]
                        if self._ws_target_entity_id in self._props
                        else None
                    )
                    if prop_bid is not None and self._ws_place_target_entity_id in self._props:
                        prop_pos = self.data.xpos[prop_bid]
                        drec = self._props[self._ws_place_target_entity_id]
                        dest_pos = self.data.xpos[drec["body_id"]]
                        sx, sy, sz = (float(v) for v in drec["spec"].size_m)
                        target_top_z = float(dest_pos[2]) + 0.5 * sz
                        dist_xy = math.hypot(float(prop_pos[0] - dest_pos[0]), float(prop_pos[1] - dest_pos[1]))
                        still_on_robot = (
                            prop_bid in bay_map
                            or self.adapter.grasped_body_id() == prop_bid
                            or float(prop_pos[2]) > 0.16
                        )
                        stayed_on_surface = (
                            dist_xy <= (max(0.5 * sx, 0.5 * sy) + 0.028)
                            and float(prop_pos[2]) >= (target_top_z - 0.008)
                        )
                        if still_on_robot:
                            self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="unload_failed_still_in_bay")
                        elif not stayed_on_surface:
                            self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="unload_rolled_off_surface")
                        else:
                            self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
                    else:
                        self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
        elif self._ws_action == "MOVE_RELATIVE" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            self._step_move_relative()
        elif self._ws_action == "NAVIGATE_TO_POSE" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            self._step_navigate_to_pose()
        elif self._ws_action == "SET_POSTURE" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            if (float(self.data.time) - self._ws_goal_start_s) >= self._ws_action_duration_s:
                self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
        elif self._ws_action == "ARM_ACTION" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            if self.adapter.is_arm_pose_action_done() or (float(self.data.time) - self._ws_goal_start_s) >= 4.0:
                self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
        elif self._ws_action == "CARGO_CLAMP" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            if (float(self.data.time) - self._ws_goal_start_s) >= self._ws_action_duration_s:
                if self._ws_clamp_target_state == "close" and self.adapter.arena.unclamp_fault_active:
                    self._clear_ws_action(status=ActionGoalStatus.FAILED, reason="clamp_fault_persists")
                else:
                    self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
        elif self._ws_action == "WAIT" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            if (float(self.data.time) - self._ws_goal_start_s) >= self._ws_action_duration_s:
                self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
        elif self._ws_action == "REOBSERVE_SCAN" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            self._ws_scan_elapsed_s += self.adapter.POLICY_DT
            if self._ws_scan_elapsed_s < 1.1:
                self.adapter.set_manual_vel_cmd(0.0, 0.55)
            elif self._ws_scan_elapsed_s < 2.2:
                self.adapter.set_manual_vel_cmd(0.0, -0.55)
            else:
                self.adapter.set_manual_vel_cmd(None)
                self._clear_ws_action(status=ActionGoalStatus.SUCCEEDED, reason="")
        elif self._ws_action == "PLAYER_DRIVE" and self._ws_goal_status == ActionGoalStatus.ACTIVE:
            self.adapter.set_manual_vel_cmd(self._ws_player_vel[0], self._ws_player_vel[1])

        self.adapter.step()
        self._update_referee_metrics()
        return self.observe(obs_mode)

    # ------------------------------------------------------------------
    # Environment-Only Perturbation, Rendering & Referee Hooks
    # ------------------------------------------------------------------

    def move_prop(
        self,
        entity_id: str,
        xy: tuple[float, float],
        *,
        update_initial_ref: bool = False,
    ) -> tuple[float, float, float]:
        """Environment-only perturbation: physically shift a prop to a new floor XY."""
        if entity_id not in self._props:
            raise KeyError(f"Unknown prop {entity_id!r}")
        rec = self._props[entity_id]
        spec: WorkshopPropSpec = rec["spec"]
        qadr = rec["qpos_adr"]
        vadr = rec["dof_adr"]
        self.data.qpos[qadr : qadr + 3] = [float(xy[0]), float(xy[1]), spec.rest_z_m]
        self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        pos = self.data.xpos[rec["body_id"]].copy()
        if update_initial_ref:
            self._initial_prop_pos[entity_id] = pos.copy()
            self._max_prop_disp_m[entity_id] = 0.0
        self._env_moved_events.append(
            {
                "entity_id": entity_id,
                "sim_time_s": float(self.data.time),
                "new_xyz": [float(pos[0]), float(pos[1]), float(pos[2])],
            }
        )
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    def swap_props(self, id_a: str, id_b: str) -> None:
        """Environment setup helper: swap two props' XY locations and refresh initial references."""
        pa = self.data.xpos[self._props[id_a]["body_id"]].copy()
        pb = self.data.xpos[self._props[id_b]["body_id"]].copy()
        self.move_prop(id_a, (float(pb[0]), float(pb[1])), update_initial_ref=True)
        self.move_prop(id_b, (float(pa[0]), float(pa[1])), update_initial_ref=True)

    def pre_fill_bay(self, entity_ids: Sequence[str]) -> None:
        """Environment setup helper (e.g. Case 7 bay-full test): physically seat up to 2 props in bay slots."""
        cpos = self.data.xpos[self.adapter.arena.chassis_id]
        r_mat = self.data.xmat[self.adapter.arena.chassis_id].reshape(3, 3)
        origin = np.asarray(self.adapter.spec["bodies"]["chassis"]["origin_m"], dtype=np.float64)
        seated = list(entity_ids)[:2]
        slot_ys = (0.012,) if len(seated) == 1 else (0.036, -0.036)
        for idx, eid in enumerate(seated):
            rec = self._props[eid]
            spec: WorkshopPropSpec = rec["spec"]
            local_target = np.array([-0.068, slot_ys[idx], 0.258 + 0.5 * float(spec.size_m[2]) + 0.002], dtype=np.float64)
            world_p = cpos + r_mat @ (local_target - origin)
            qadr = rec["qpos_adr"]
            vadr = rec["dof_adr"]
            self.data.qpos[qadr : qadr + 3] = world_p
            self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[vadr : vadr + 6] = 0.0
            self._bay_entry_time_s[eid] = float(self.data.time)
        # Close clamp gently around the seated props
        stroke = 0.060 if len(seated) == 1 else 0.042
        self.adapter.cargo_target_rad = stroke / self.adapter.cargo_ratio
        init_slide = 0.025 if len(seated) == 1 else 0.042
        self.data.qpos[self.adapter.cq[-1]] = init_slide / self.adapter.cargo_ratio
        self.data.qpos[self.adapter.cq[:2]] = init_slide
        mujoco.mj_forward(self.model, self.data)
        for _ in range(30 if len(seated) == 1 else 15):
            self.adapter.step()
        self._update_referee_metrics()

    def spawn_obstacle(
        self,
        xy: tuple[float, float],
        size_xyz: tuple[float, float, float] = (0.14, 0.48, 0.36),
        *,
        label: str | None = None,
    ) -> str:
        """Spawn a solid obstacle wall at floor XY (blocks both mj_ray camera LOS & wheel path)."""
        slot = next((o for o in self._obstacles if not o["active"]), self._obstacles[-1])
        sx, sy, sz = (max(0.02, float(v)) for v in size_xyz)
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        gid = slot["geom_id"]
        mid = slot["mocap_id"]
        self.model.geom_size[gid] = np.array([hx, hy, hz], dtype=np.float64)
        self.model.geom_rbound[gid] = math.hypot(hx, hy, hz)
        self.data.mocap_pos[mid] = np.array([float(xy[0]), float(xy[1]), hz], dtype=np.float64)
        self.data.mocap_quat[mid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        slot["active"] = True
        slot["xy"] = (float(xy[0]), float(xy[1]))
        slot["size_xyz"] = (sx, sy, sz)
        slot["label"] = label or slot["geom_name"]
        mujoco.mj_forward(self.model, self.data)
        return str(slot["geom_name"])

    def clear_obstacles(self) -> None:
        """Remove all dynamically spawned workshop obstacles."""
        for slot in self._obstacles:
            slot["active"] = False
            self.data.mocap_pos[slot["mocap_id"]] = np.array([0.0, 0.0, -3.0], dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)

    def inject_persistent_clamp_fault(self, active: bool = True) -> None:
        """Environment-only fault switch: disable/force open the cargo bay clamp hardware."""
        self.adapter.arena.inject_unclamp_fault(bool(active))

    def render_external_frame(self, width: int = 960, height: int = 540) -> np.ndarray:
        """Render a crisp 3/4 isometric workshop overview RGB frame (height, width, 3) uint8."""
        w, h = int(width), int(height)
        if self._ext_renderer is None or self._ext_renderer_size != (h, w):
            if self._ext_renderer is not None:
                self._ext_renderer.close()
            self._ext_renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._ext_renderer_size = (h, w)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        rx, ry, _ = self.adapter.arena.robot_xy_yaw()
        cam.lookat[:] = [0.42 * rx + 0.45, 0.30 * ry, 0.14]
        cam.distance = 2.15
        cam.azimuth = 132.0
        cam.elevation = -27.0
        self._ext_renderer.update_scene(self.data, camera=cam)
        return self._ext_renderer.render().copy()

    def ground_truth_for_referee(self) -> dict[str, Any]:
        """Full ground-truth state snapshot EXCLUSIVELY for the independent referee (never fed to policies)."""
        rx, ry, yaw = self.adapter.arena.robot_xy_yaw()
        r_mat = self.data.xmat[self.adapter.arena.chassis_id].reshape(3, 3)
        up_z = float(r_mat[2, 2])
        bay_map = self.adapter.bay_prop_slots()
        held_bid = self.adapter.grasped_body_id()
        cont = self.adapter.containment_state()

        props_gt: dict[str, dict[str, Any]] = {}
        for eid, rec in self._props.items():
            bid = rec["body_id"]
            qadr = rec["qpos_adr"]
            vadr = rec["dof_adr"]
            pos = self.data.xpos[bid]
            quat = self.data.qpos[qadr + 3 : qadr + 7]
            lin_vel = self.data.qvel[vadr : vadr + 3]
            in_bay = bid in bay_map
            slot = int(bay_map[bid]["slot"]) if in_bay else None
            # Physically supported: low vertical velocity and resting on bay floor or workshop floor
            supported = bool(abs(float(lin_vel[2])) < 0.08 and (in_bay or float(pos[2]) <= rec["spec"].rest_z_m + 0.025))
            props_gt[eid] = {
                "entity_id": eid,
                "kind": rec["spec"].kind,
                "body_id": bid,
                "pos_world_m": [float(pos[0]), float(pos[1]), float(pos[2])],
                "quat_wxyz": [float(v) for v in quat],
                "lin_vel_mps": [float(v) for v in lin_vel],
                "height_z": float(pos[2]),
                "in_bay": in_bay,
                "bay_slot": slot,
                "supported": supported,
                "grasped": bool(held_bid == bid),
                "entry_time_s": self._bay_entry_time_s.get(eid),
                "max_displacement_m": float(self._max_prop_disp_m.get(eid, 0.0)),
            }

        return {
            "sim_time_s": float(self.data.time),
            "wall_ts_ms": int(time.time() * 1000),
            "tick_seq": int(self.adapter.tick_seq),
            "task_epoch": int(self.task_epoch),
            "robot_xy_yaw": [rx, ry, yaw],
            "up_z": up_z,
            "all_safe": bool(np.isfinite(self.data.qpos).all() and up_z >= 0.70),
            "goal_status": self._ws_goal_status.value if (self._ws_action is not None or self._ws_goal_status != ActionGoalStatus.IDLE) else self.adapter.goal_status.value,
            "hold_reason": self._ws_hold_reason if self._ws_hold_reason else self.adapter.hold_reason,
            "active_skill": self._ws_action if self._ws_action is not None else self.adapter.active_skill,
            "manip_phase": self.adapter.manip_phase if self._ws_phase == "PICKING" else self._ws_phase,
            "held_body_id": held_bid,
            "held_entity_id": self._body_to_entity_id.get(held_bid) if held_bid is not None else None,
            "containment": cont.to_dict(),
            "props": props_gt,
            "max_displacement_m": dict(self._max_prop_disp_m),
            "bay_entry_times_s": dict(self._bay_entry_time_s),
            "active_faults": {
                "unclamp_fault_active": bool(self.adapter.arena.unclamp_fault_active),
                "active_obstacles": [
                    {"geom_name": o["geom_name"], "xy": list(o["xy"]), "size_xyz": list(o["size_xyz"])}
                    for o in self._obstacles
                    if o["active"]
                ],
            },
            "stale_commands_rejected": int(self.stale_commands_rejected),
            "expired_commands_rejected": int(self.expired_commands_rejected),
            "env_moved_events": list(self._env_moved_events),
        }

    def close(self) -> None:
        if self._ext_renderer is not None:
            self._ext_renderer.close()
            self._ext_renderer = None
        if self._depth_renderer is not None:
            self._depth_renderer.close()
            self._depth_renderer = None
        self.adapter.close()
