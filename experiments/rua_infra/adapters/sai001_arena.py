"""Composite MuJoCo Arena & Live Fault Injectors for Sai Robot 001 (Sai_Agent_001).

Builds a unified XML arena around the read-only ``Sai_Agent_001/models/full/visual.xml``
asset without modifying ``S:/Works/Sai_Robots/``. Supports:
- Flat pickup & clamp staging zone (x in [-1.0, 0.65])
- Configurable obstacle bumps (course_0..2, 18 mm or 25 mm)
- Multi-riser staircase (20 mm / 40 mm / 60 mm)
- Pre-placed underground mocap anomaly bodies for lock-free live fault injection:
  * ``riser_60mm`` (steep 60 mm step exceeding stairs_40 capability)
  * ``roadblock`` (0.28 m high lane-blocking barrier requiring System 2 steer-around)
- True MuJoCo ``mj_ray`` terrain scanning strictly isolated to terrain geom group 2.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


TERRAIN_GEOM_GROUP = 2
_RAY_GEOMGROUP = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)

# Exact 8x3 wheel-corridor scan offsets from sai_agent.control.SCAN_XY
SCAN_XY_8X3 = np.array(
    [(x, y) for x in (-0.36, -0.18, 0.0, 0.18, 0.36, 0.54, 0.72, 0.90) for y in (-0.24, 0.0, 0.24)],
    dtype=np.float64,
)
WHEEL_XY_4 = np.array(
    [[0.115, 0.146], [0.115, -0.146], [-0.115, 0.146], [-0.115, -0.146]],
    dtype=np.float64,
)


def resolve_sai_labs_root() -> Path:
    """Resolve Sai_Labs repository root."""
    return Path(__file__).resolve().parents[3]


def resolve_sai_robots_root() -> Path:
    """Resolve sibling read-only Sai_Robots repository root."""
    candidates: list[Path] = []
    env = os.environ.get("SAI_ROBOTS_ROOT")
    if env:
        candidates.append(Path(env))
    labs_root = resolve_sai_labs_root()
    candidates.extend(
        [
            labs_root.parent / "Sai_Robots",
            Path("/content/Sai_Robots"),
            Path("/home/sai/Projects/Sai_Robots"),
        ]
    )
    for c in candidates:
        try:
            if (c / "robots" / "catalog.json").is_file():
                return c.resolve()
        except OSError:
            continue
    raise FileNotFoundError(
        "Cannot locate Sai_Robots root (set SAI_ROBOTS_ROOT). Checked: "
        + ", ".join(str(p) for p in candidates)
    )


@dataclass(frozen=True)
class ArenaConfig:
    """Configuration for Sai001RuaArena layout."""

    preset: str = "composite_full"  # "composite_full" | "flat" | "stairs_40" | "stairs_20" | "stairs_60"
    bump_height_m: float = 0.018
    stair_riser_m: float = 0.040
    stair_tread_m: float = 0.220
    stair_count: int = 4
    stair_width_m: float = 1.40
    use_visual_xml: bool = True
    item_offset_xy: tuple[float, float] = (0.0, 0.0)
    dropoff_xy: tuple[float, float] | None = None


def build_arena_xml(config: ArenaConfig | None = None, *, sai_robots_root: Path | None = None) -> str:
    """Build composite MuJoCo XML string with absolute mesh paths and terrain group=2."""
    cfg = config or ArenaConfig()
    robots_root = sai_robots_root or resolve_sai_robots_root()
    model_dir = robots_root / "robots" / "Sai_Agent_001" / "models" / "full"
    xml_name = "visual.xml" if cfg.use_visual_xml and (model_dir / "visual.xml").is_file() else "robot.xml"
    xml_path = model_dir / xml_name

    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Make all asset file paths absolute so XML compiles from any working dir
    for tag in ("mesh", "texture", "hfield"):
        for node in root.findall(f".//asset/{tag}"):
            rel = node.get("file")
            if rel and not Path(rel).is_absolute():
                node.set("file", str((model_dir / rel).resolve()))

    world = root.find("worldbody")
    if world is None:
        raise ValueError(f"Malformed MJCF missing <worldbody>: {xml_path}")

    # Ensure ground belongs to terrain geom group=2 for clean mj_ray isolation
    ground = world.find("geom[@name='ground']")
    if ground is not None:
        ground.set("group", str(TERRAIN_GEOM_GROUP))
        if cfg.preset in ("stairs_40", "stairs_20", "stairs_60"):
            ground.set("pos", "0 0 -0.002")

    # Adjust or disable the 3 course bumps (course_0..2)
    bump_positions = [0.78, 1.08, 1.38] if cfg.preset == "composite_full" else [0.55, 0.90, 1.25]
    for idx in range(3):
        cnode = world.find(f"geom[@name='course_{idx}']")
        if cnode is not None:
            cnode.set("group", str(TERRAIN_GEOM_GROUP))
            if cfg.preset == "composite_full" and cfg.bump_height_m > 0.0:
                cnode.set("pos", f"{bump_positions[idx]} 0 {cfg.bump_height_m - 0.04:.6f}")
            else:
                # Park bumps below ground when running pure flat or pure stair preset
                cnode.set("pos", f"{bump_positions[idx]} 0 -1.0")

    # Apply initial cargo item XY perturbation if requested
    ox, oy = float(cfg.item_offset_xy[0]), float(cfg.item_offset_xy[1])
    if abs(ox) > 1e-7 or abs(oy) > 1e-7:
        item_body = world.find("body[@name='item']")
        if item_body is not None:
            p = np.fromstring(item_body.get("pos", "0.24 0 0.0204"), sep=" ")
            p[0] += ox
            p[1] += oy
            item_body.set("pos", " ".join(f"{v:.8f}" for v in p))

    # Add staircase segments (terrain group=2) for stair / composite presets
    if cfg.preset in ("composite_full", "stairs_20", "stairs_40", "stairs_60"):
        riser = (
            0.020
            if cfg.preset == "stairs_20"
            else 0.040
            if cfg.preset == "stairs_40"
            else 0.060
            if cfg.preset == "stairs_60"
            else float(cfg.stair_riser_m)
        )
        start_x = 1.68 if cfg.preset == "composite_full" else 0.45
        tread = float(cfg.stair_tread_m) if cfg.preset == "composite_full" else 0.18
        count = int(cfg.stair_count)
        width = float(cfg.stair_width_m)

        if cfg.preset == "composite_full":
            # Stairs start after the bump corridor at x=1.68
            for j in range(1, count + 1):
                left = start_x + (j - 1) * tread
                right = (start_x + j * tread) if j < count else (start_x + j * tread + 1.8)
                h = riser * j
                body = ET.SubElement(
                    world,
                    "body",
                    name=f"stair_segment_{j}",
                    mocap="true",
                    pos=f"{0.5 * (left + right):.6f} 0 {h - 0.5:.6f}",
                )
                ET.SubElement(
                    body,
                    "geom",
                    name=f"stair_surface_{j}",
                    type="box",
                    size=f"{0.5 * (right - left):.6f} {0.5 * width:.6f} 0.5",
                    rgba=".35 .45 .56 1",
                    group=str(TERRAIN_GEOM_GROUP),
                    contype="2",
                    conaffinity="5",
                )
        else:
            boundaries = [-1.0, *[start_x + i * tread for i in range(count)], 3.2]
            for j, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                h = riser * j
                body = ET.SubElement(
                    world,
                    "body",
                    name=f"stair_segment_{j}",
                    mocap="true",
                    pos=f"{0.5 * (left + right):.6f} 0 {h - 0.5:.6f}",
                )
                ET.SubElement(
                    body,
                    "geom",
                    name=f"stair_surface_{j}",
                    type="box",
                    size=f"{0.5 * (right - left):.6f} {0.5 * width:.6f} 0.5",
                    rgba=".35 .45 .56 1",
                    group=str(TERRAIN_GEOM_GROUP),
                    contype="2",
                    conaffinity="5",
                )

    # Add visual dropoff target mat if configured (contype=0, conaffinity=0, visual group=1)
    if cfg.dropoff_xy is not None:
        dx, dy = float(cfg.dropoff_xy[0]), float(cfg.dropoff_xy[1])
        pad = ET.SubElement(
            world,
            "body",
            name="dropoff_pad",
            mocap="true",
            pos=f"{dx:.4f} {dy:.4f} 0.001",
        )
        ET.SubElement(
            pad,
            "geom",
            name="dropoff_pad_outer",
            type="box",
            size="0.14 0.14 0.001",
            rgba=".10 .78 .38 1",
            group="1",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            pad,
            "geom",
            name="dropoff_pad_inner",
            type="box",
            pos="0 0 0.0005",
            size="0.06 0.06 0.001",
            rgba=".95 .95 .95 1",
            group="1",
            contype="0",
            conaffinity="0",
        )

    # Pre-place mocap anomaly bodies underground (z=-2.0) for lock-free live fault injection
    anom_step = ET.SubElement(
        world,
        "body",
        name="anomaly_riser_60",
        mocap="true",
        pos="0.0 0.0 -2.0",
    )
    ET.SubElement(
        anom_step,
        "geom",
        name="anomaly_riser_60_geom",
        type="box",
        size="0.18 0.55 0.030",  # top at pos.z + 0.030 => pos.z = floor_z + 0.030 yields +0.060 m step
        rgba=".95 .42 .12 1",
        group=str(TERRAIN_GEOM_GROUP),
        contype="2",
        conaffinity="5",
    )

    anom_block = ET.SubElement(
        world,
        "body",
        name="anomaly_roadblock",
        mocap="true",
        pos="0.0 0.0 -2.0",
    )
    ET.SubElement(
        anom_block,
        "geom",
        name="anomaly_roadblock_geom",
        type="box",
        size="0.10 0.38 0.14",  # 28 cm tall barrier directly visible to main_camera & ray scan
        rgba=".90 .16 .16 1",
        group=str(TERRAIN_GEOM_GROUP),
        contype="2",
        conaffinity="5",
    )

    return ET.tostring(root, encoding="unicode")


def raycast_terrain_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    world_xy: np.ndarray,
    *,
    ray_start_z: float = 2.0,
) -> np.ndarray:
    """Query exact MuJoCo terrain surface Z beneath (N, 2) world XY coordinates."""
    pts = np.asarray(world_xy, dtype=np.float64)
    n = pts.shape[0]
    out = np.zeros(n, dtype=np.float64)
    pnt = np.empty(3, dtype=np.float64)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid = np.empty(1, dtype=np.int32)
    for i in range(n):
        pnt[0] = pts[i, 0]
        pnt[1] = pts[i, 1]
        pnt[2] = ray_start_z
        dist = mujoco.mj_ray(model, data, pnt, vec, _RAY_GEOMGROUP, 1, -1, geomid)
        if dist >= 0.0:
            out[i] = ray_start_z - dist
        else:
            out[i] = 0.0
    return out


class Sai001RuaArena:
    """Runtime manager for composite terrain & deterministic/live fault injection."""

    def __init__(
        self,
        config: ArenaConfig | None = None,
        *,
        sai_robots_root: Path | None = None,
        xml_override: str | None = None,
    ) -> None:
        self.config = config or ArenaConfig()
        self.robots_root = sai_robots_root or resolve_sai_robots_root()
        xml_str = xml_override if xml_override is not None else build_arena_xml(self.config, sai_robots_root=self.robots_root)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)

        self.chassis_id = self.model.body("chassis").id
        self.item_body_id = self.model.body("item").id
        self.item_geom_id = self.model.geom("item_box").id
        self.item_joint_id = self.model.joint("item_free").id
        self.item_qpos_adr = int(self.model.jnt_qposadr[self.item_joint_id])
        self.item_dof_adr = int(self.model.jnt_dofadr[self.item_joint_id])

        self._anom_riser_mocap_id = int(self.model.body_mocapid[self.model.body("anomaly_riser_60").id])
        self._anom_block_mocap_id = int(self.model.body_mocapid[self.model.body("anomaly_roadblock").id])

        self.active_anomaly: str = "none"
        self.unclamp_fault_active: bool = False
        self.last_box_shift_xy: tuple[float, float] = (0.0, 0.0)
        self.reset()

    def reset(self, *, item_offset_xy: tuple[float, float] = (0.0, 0.0)) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.active_anomaly = "none"
        self.unclamp_fault_active = False
        self.last_box_shift_xy = (float(item_offset_xy[0]), float(item_offset_xy[1]))
        if abs(item_offset_xy[0]) > 1e-7 or abs(item_offset_xy[1]) > 1e-7:
            self.data.qpos[self.item_qpos_adr] += float(item_offset_xy[0])
            self.data.qpos[self.item_qpos_adr + 1] += float(item_offset_xy[1])
        mujoco.mj_forward(self.model, self.data)

    def robot_xy_yaw(self) -> tuple[float, float, float]:
        r = self.data.xmat[self.chassis_id].reshape(3, 3)
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
        return float(self.data.qpos[0]), float(self.data.qpos[1]), yaw

    def scan_corridor_heights(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (scan_24, wheel_4) world terrain heights via true MuJoCo raycasts."""
        rx, ry, yaw = self.robot_xy_yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        scan_world = np.array([rx, ry], dtype=np.float64) + SCAN_XY_8X3 @ rot.T
        wheel_world = np.array([rx, ry], dtype=np.float64) + WHEEL_XY_4 @ rot.T
        ray_top = max(2.0, float(self.data.qpos[2]) + 1.5)
        scan_24 = raycast_terrain_z(self.model, self.data, scan_world, ray_start_z=ray_top)
        wheel_4 = raycast_terrain_z(self.model, self.data, wheel_world, ray_start_z=ray_top)
        return scan_24, wheel_4

    def distill_terrain_summary(self, scan_24: np.ndarray) -> dict[str, float | bool]:
        """Distill corridor height scan + dense 0.06m lookahead strip into 4-key terrain_summary."""
        grid = np.asarray(scan_24, dtype=np.float64).reshape(8, 3)
        base_z = float(np.median(grid[1:3, :]))  # around x in [-0.18, 0.0]
        ahead = grid[3:, :] - base_z  # x in [+0.18, +0.90]

        # Dense center-corridor ray probe (0.06 m spacing) using single-step edge diff
        # so multi-riser 40mm stairs report ~0.04m per riser while 60mm step / 28cm roadblock stand out.
        rx, ry, yaw = self.robot_xy_yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        dense_xs = np.arange(0.06, 0.97, 0.06)
        dense_local = np.array(
            [(x, y) for x in dense_xs for y in (-0.12, 0.0, 0.12)],
            dtype=np.float64,
        )
        dense_world = np.array([rx, ry], dtype=np.float64) + dense_local @ rot.T
        ray_top = max(2.0, float(self.data.qpos[2]) + 1.5)
        dense_z = raycast_terrain_z(self.model, self.data, dense_world, ray_start_z=ray_top).reshape(len(dense_xs), 3)
        edges = np.diff(dense_z, axis=0)

        ahead_max_step = max(0.0, float(np.max(edges)), float(np.max(dense_z[0, :] - base_z)))
        ahead_min_drop = min(0.0, float(np.min(edges)), float(np.min(dense_z[0, :] - base_z)))
        xs = np.array([-0.36, -0.18, 0.0, 0.18, 0.36, 0.54, 0.72, 0.90], dtype=np.float64)[3:]
        zs = grid[3:, 1]  # center line
        dx = xs - xs.mean()
        slope_rad = math.atan(float(np.dot(dx, zs - zs.mean())) / max(1e-8, float(np.dot(dx, dx))))
        return {
            "ahead_max_step_m": ahead_max_step,
            "ahead_min_drop_m": ahead_min_drop,
            "slope_deg": math.degrees(slope_rad),
            "extero_valid": True,
        }

    # ------------------------------------------------------------------
    # Live & Programmatic Fault Injectors (K / U / O)
    # ------------------------------------------------------------------

    def inject_box_shift(self, dx_m: float = 0.045, dy_m: float = 0.055) -> tuple[float, float, float]:
        """Fault 1 (Key K): Shift the 100 g cargo box so scripted blind grasp misses."""
        adr = self.item_qpos_adr
        vadr = self.item_dof_adr
        self.data.qpos[adr] += float(dx_m)
        self.data.qpos[adr + 1] += float(dy_m)
        self.data.qpos[adr + 2] = max(0.021, float(self.data.qpos[adr + 2]))
        self.data.qvel[vadr : vadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.last_box_shift_xy = (
            self.last_box_shift_xy[0] + float(dx_m),
            self.last_box_shift_xy[1] + float(dy_m),
        )
        pos = self.data.xpos[self.item_body_id]
        return (float(pos[0]), float(pos[1]), float(pos[2]))

    def inject_unclamp_fault(self, active: bool = True) -> None:
        """Fault 2 (Key U): Disable/open cargo bay belt clamp so cargo becomes unsecured."""
        self.unclamp_fault_active = bool(active)

    def inject_terrain_anomaly(
        self,
        mode: str = "riser_60mm",
        *,
        ahead_dist_m: float = 0.52,
    ) -> str:
        """Fault 3 (Key O): Spawn a 60 mm steep riser or lane roadblock ahead of robot."""
        norm = str(mode).strip().lower()
        rx, ry, yaw = self.robot_xy_yaw()
        tx = rx + float(ahead_dist_m) * math.cos(yaw)
        ty = ry + float(ahead_dist_m) * math.sin(yaw)
        floor_z = float(raycast_terrain_z(self.model, self.data, np.array([[tx, ty]]))[0])
        quat_wxyz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)

        if norm == "clear":
            self.data.mocap_pos[self._anom_riser_mocap_id] = [0.0, 0.0, -2.0]
            self.data.mocap_pos[self._anom_block_mocap_id] = [0.0, 0.0, -2.0]
            self.active_anomaly = "none"
        elif norm == "riser_60mm":
            self.data.mocap_pos[self._anom_block_mocap_id] = [0.0, 0.0, -2.0]
            self.data.mocap_pos[self._anom_riser_mocap_id] = [tx, ty, floor_z + 0.030]
            self.data.mocap_quat[self._anom_riser_mocap_id] = quat_wxyz
            self.active_anomaly = "riser_60mm"
        elif norm == "roadblock":
            self.data.mocap_pos[self._anom_riser_mocap_id] = [0.0, 0.0, -2.0]
            self.data.mocap_pos[self._anom_block_mocap_id] = [tx, ty, floor_z + 0.140]
            self.data.mocap_quat[self._anom_block_mocap_id] = quat_wxyz
            self.active_anomaly = "roadblock"
        else:
            raise ValueError(f"Unknown terrain anomaly mode {mode!r}")

        mujoco.mj_forward(self.model, self.data)
        return self.active_anomaly
