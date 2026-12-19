"""HiWET 50 Hz Deterministic DLS-IK, Gravity Feedforward, and KMP Stability Limiter for Goose V3 WBC."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import mujoco
import numpy as np

from ...plant import RobotSpec, load_model, spec_for
from ..abi import V3_BEAK_AXIS, V3_BEAK_MAX_RAD, V3_BEAK_MIN_RAD, V3_N_JOINTS
from ..terrain_arena import FLOOR_Z_BASE

WBC_COM_HEIGHT_RANGE: tuple[float, float] = (0.160, 0.340)
WBC_TORSO_PITCH_RANGE: tuple[float, float] = (-0.10, 1.10)
WBC_TORSO_PITCH_CMD_IDX: int = 10  # obs[266] (cmd[10], formerly reserved_jump)
WBC_FLOOR_CLEARANCE_M: float = 0.008
WBC_PINCH_FLOOR_CLEARANCE_M: float = 0.002
WBC_UPPER_INSET_RAD: float = 0.030
WBC_BEAK_ACTIVE_INSET_RAD: float = 0.015

# Sole half-extents around left/right foot center sites for conservative support-polygon margin
_FOOT_HALF_LEN_X_M: float = 0.085
_FOOT_HALF_WID_Y_M: float = 0.055
# Exact 18-DOF balanced-MuJoCo cubic calibration (a*tp^3 + b*tp^2 + c*tp + d) mapping
# torso_pitch -> (torso.xipos.x - foot_mid_x, torso.xipos.z - subtree_com.z) with <2.6 mm max 2D error across [-0.10, 1.10].
_VIRTUAL_TORSO_X_COEFFS: dict[str, tuple[float, float, float, float]] = {
    "light": (0.013904, 0.034751, -0.050301, -0.026892),
    "heavy": (0.010313, 0.044076, -0.051222, -0.035663),
}
_VIRTUAL_TORSO_Z_COEFFS: dict[str, tuple[float, float, float, float]] = {
    "light": (-0.018398, 0.053171, 0.012006, 0.026993),
    "heavy": (-0.017877, 0.049987, 0.022822, 0.025533),
}


def virtual_torso_xipos_offsets(torso_pitch: float, mass: str = "light") -> tuple[float, float, float, float]:
    """Return calibrated (x_bias, z_off, dx_bias_dp, dz_off_dp) for torso.xipos at balanced 18-DOF squat."""
    key = "heavy" if mass == "heavy" else "light"
    ax, bx, cx, dx = _VIRTUAL_TORSO_X_COEFFS[key]
    az, bz, cz, dz = _VIRTUAL_TORSO_Z_COEFFS[key]
    tp = float(torso_pitch)
    x_bias = ((ax * tp + bx) * tp + cx) * tp + dx
    z_off = ((az * tp + bz) * tp + cz) * tp + dz
    dx_dp = (3.0 * ax * tp + 2.0 * bx) * tp + cx
    dz_dp = (3.0 * az * tp + 2.0 * bz) * tp + cz
    return float(x_bias), float(z_off), float(dx_dp), float(dz_dp)


@dataclass(frozen=True)
class BeakEECommand:
    """High-level 6-D beak end-effector goal for HiWET whole-body IK decomposition."""

    target_pos_xyz: tuple[float, float, float]
    target_pitch_rad: float = 0.0
    target_yaw_rad: float = 0.0
    beak_aperture_rad: float = 0.0
    frame: str = "world_stabilized"  # "world_stabilized" | "torso"
    target_roll_rad: float | None = None
    pinch_mode: bool = False
    payload_mass_kg: float = 0.0

    def __post_init__(self) -> None:
        if len(self.target_pos_xyz) != 3 or not all(math.isfinite(float(v)) for v in self.target_pos_xyz):
            raise ValueError(f"Expected finite 3-D target_pos_xyz, got {self.target_pos_xyz}")
        if self.frame not in ("world_stabilized", "torso"):
            raise ValueError(f"Unknown frame {self.frame!r}; expected 'world_stabilized' or 'torso'")
        if not math.isfinite(float(self.target_pitch_rad)) or not math.isfinite(float(self.target_yaw_rad)):
            raise ValueError("target_pitch_rad and target_yaw_rad must be finite")
        if not math.isfinite(float(self.beak_aperture_rad)):
            raise ValueError("beak_aperture_rad must be finite")
        if float(self.payload_mass_kg) < 0.0 or not math.isfinite(float(self.payload_mass_kg)):
            raise ValueError(f"payload_mass_kg must be >= 0, got {self.payload_mass_kg}")


@dataclass(frozen=True)
class BeakIKResult:
    """Deterministic HiWET whole-body decomposition output fed to loco_manip_wbc_v3."""

    target_com_height: float
    target_torso_pitch: float
    upper_6dof: np.ndarray  # (6,) float32 absolute rad targets (kinematic + gravity FF)
    upper_6dof_kinematic: np.ndarray  # (6,) float32 pure kinematic solution before gravity FF
    gravity_ff_rad: np.ndarray  # (6,) float32 tau_g / kp gravity compensation offset
    beak_ee_pos_world: np.ndarray  # (3,) float32 achieved EE world position
    beak_ee_pos_local: np.ndarray  # (3,) float32 achieved EE position in foot-stabilized ego frame
    beak_ee_err_m: float  # distance to KMP-clamped feasible target
    raw_target_err_m: float  # distance to original unclamped target
    beak_pitch_err_rad: float
    beak_yaw_err_rad: float
    reach_saturated: bool
    stability_clamped: bool
    floor_clamped: bool
    com_support_margin_m: float
    iterations: int


@lru_cache(maxsize=2)
def _cached_ik_context(mass: str = "light") -> tuple[mujoco.MjModel, mujoco.MjData, RobotSpec, dict[str, int]]:
    model = load_model(mass)
    data = mujoco.MjData(model)
    spec = spec_for(mass, model)
    ids = {
        "torso": int(model.body("torso").id),
        "head": int(model.body("head_roll").id),
        "beak_tip": int(model.site("beak_tip").id),
        "grip": int(model.site("grip").id),
        "right_foot": int(model.site("right_foot_center").id),
        "left_foot": int(model.site("left_foot_center").id),
        "right_ankle": int(model.body("right_ankle_roll").id),
        "left_ankle": int(model.body("left_ankle_roll").id),
    }
    return model, data, spec, ids


def _rot_to_zyx_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) from 3x3 rotation matrix R = Rz(yaw) Ry(pitch) Rx(roll).

    Sign convention: +pitch bows forward (+X tilts down toward -Z); +yaw rotates CCW about +Z.
    """
    pitch = float(math.atan2(-float(rot[2, 0]), math.hypot(float(rot[2, 1]), float(rot[2, 2]))))
    roll = float(math.atan2(float(rot[2, 1]), float(rot[2, 2])))
    yaw = float(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
    return roll, pitch, yaw


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w = cy * cp * cr + sy * sp * sr
    x = cy * cp * sr - sy * sp * cr
    y = cy * sp * cr + sy * cp * sr
    z = sy * cp * cr - cy * sp * sr
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _wrap_angle(ang: float) -> float:
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


def _orient_error_world(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """Small-angle world-frame rotation vector moving r_cur -> r_des."""
    # Exact skew-symmetric log approximation: 0.5 * sum_i (c_i x d_i)
    return 0.5 * (
        np.cross(r_cur[:, 0], r_des[:, 0])
        + np.cross(r_cur[:, 1], r_des[:, 1])
        + np.cross(r_cur[:, 2], r_des[:, 2])
    )


def compute_com_support_margin(
    com_xy: np.ndarray,
    foot_right_xy: np.ndarray,
    foot_left_xy: np.ndarray,
    yaw_rad: float,
    *,
    half_len_x: float = _FOOT_HALF_LEN_X_M,
    half_wid_y: float = _FOOT_HALF_WID_Y_M,
) -> float:
    """Signed distance (m) from CoM XY projection to the conservative foot support rectangle (>0 inside)."""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rot_t = np.array([[cy, sy], [-sy, cy]], dtype=np.float64)
    c_e = rot_t @ np.asarray(com_xy, dtype=np.float64)
    r_e = rot_t @ np.asarray(foot_right_xy, dtype=np.float64)
    l_e = rot_t @ np.asarray(foot_left_xy, dtype=np.float64)

    x_min = min(float(r_e[0]), float(l_e[0])) - float(half_len_x)
    x_max = max(float(r_e[0]), float(l_e[0])) + float(half_len_x)
    y_min = min(float(r_e[1]), float(l_e[1])) - float(half_wid_y)
    y_max = max(float(r_e[1]), float(l_e[1])) + float(half_wid_y)

    dx_in = min(float(c_e[0]) - x_min, x_max - float(c_e[0]))
    dy_in = min(float(c_e[1]) - y_min, y_max - float(c_e[1]))
    if dx_in >= 0.0 and dy_in >= 0.0:
        return float(min(dx_in, dy_in))
    dx_out = max(0.0, -dx_in)
    dy_out = max(0.0, -dy_in)
    return float(-math.hypot(dx_out, dy_out))


def _set_virtual_torso(
    qpos: np.ndarray,
    *,
    foot_mid_xy: np.ndarray,
    floor_z: float,
    yaw_rad: float,
    com_h: float,
    torso_pitch: float,
    torso_ipos_local: np.ndarray,
    mass: str = "light",
) -> np.ndarray:
    """Place torso body CoM at calibrated 18-DOF balanced offset for (com_h, torso_pitch) with zero roll."""
    r_des = _rpy_to_rot(0.0, torso_pitch, yaw_rad)
    fwd_xy = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
    x_bias, z_off, _, _ = virtual_torso_xipos_offsets(torso_pitch, mass=mass)
    p_xipos_des = np.array(
        [
            float(foot_mid_xy[0]) + x_bias * float(fwd_xy[0]),
            float(foot_mid_xy[1]) + x_bias * float(fwd_xy[1]),
            float(floor_z) + float(com_h) + z_off,
        ],
        dtype=np.float64,
    )
    q_out = qpos.copy()
    q_out[:3] = p_xipos_des - r_des @ torso_ipos_local
    q_out[3:7] = _rpy_to_quat_wxyz(0.0, torso_pitch, yaw_rad)
    return q_out


def compute_upper_gravity_feedforward(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    *,
    beak_site_id: int,
    payload_mass_kg: float = 0.0,
    gravity_comp_scale: float = 1.0,
) -> np.ndarray:
    """Compute PD position-target gravity feedforward (tau_g / kp) for upper 5-DOF joints + beak (0)."""
    if gravity_comp_scale <= 0.0:
        return np.zeros(6, dtype=np.float32)

    qvel_saved = data.qvel.copy()
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Note: for upper 5-DOF neck/head joints, foot reaction Jacobians are identically zero,
    # so data.qfrc_bias[vadr[:5]] equals supported_torque()[:5] identically.
    vadr5 = np.asarray(spec.qvel_adr[:5], dtype=np.int64)
    tau_hold = data.qfrc_bias[vadr5].astype(np.float64).copy()

    if payload_mass_kg > 0.0:
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(model, data, jacp, None, beak_site_id)
        g_mag = abs(float(model.opt.gravity[2]))
        f_hold_world = np.array([0.0, 0.0, float(payload_mass_kg) * g_mag], dtype=np.float64)
        tau_hold += jacp[:, vadr5].T @ f_hold_world

    data.qvel[:] = qvel_saved
    kp5 = np.asarray(spec.kp[:5], dtype=np.float64)
    dq = float(gravity_comp_scale) * (tau_hold / np.maximum(kp5, 1e-6))
    # Conservative cap (head_roll has kp=2 Nm/rad) so gravity FF stays smooth & inside stops
    caps = np.array([0.12, 0.18, 0.18, 0.18, 0.10], dtype=np.float64)
    dq = np.clip(dq, -caps, caps)
    out = np.zeros(6, dtype=np.float32)
    out[:5] = dq.astype(np.float32)
    return out


def solve_beak_ee_ik(
    cmd: BeakEECommand,
    qpos: np.ndarray,
    *,
    mass: str = "light",
    floor_z: float | None = None,
    ee_site: str = "grip",
    compensate_live_torso: bool = True,
    gravity_comp_scale: float = 1.0,
    min_support_margin_m: float = 0.015,
    max_forward_reach_m: float = 0.58,
    max_lateral_reach_m: float = 0.34,
    max_iters: int = 24,
    damping: float = 1.5e-3,
    tol_pos_m: float = 2.0e-4,
    model: mujoco.MjModel | None = None,
    scratch: mujoco.MjData | None = None,
) -> BeakIKResult:
    """Decompose BeakEECommand + live qpos -> (target_com_height, target_torso_pitch, upper_6dof[0:6]).

    Uses MuJoCo Jacobian damped-least-squares (DLS) IK across coupled whole-body
    [target_com_height, target_torso_pitch, upper_5dof] plus live-torso bobbing polish,
    supported_torque/kp gravity feedforward, and KMP floor/support-polygon clamping.
    """
    if model is None or scratch is None:
        m, d, spec, ids = _cached_ik_context(mass)
    else:
        m = model
        d = scratch
        spec = spec_for(mass, m)
        ids = {
            "torso": int(m.body("torso").id),
            "head": int(m.body("head_roll").id),
            "beak_tip": int(m.site("beak_tip").id),
            "grip": int(m.site("grip").id),
            "right_foot": int(m.site("right_foot_center").id),
            "left_foot": int(m.site("left_foot_center").id),
            "right_ankle": int(m.body("right_ankle_roll").id),
            "left_ankle": int(m.body("left_ankle_roll").id),
        }

    if ee_site not in ("beak_tip", "grip"):
        raise ValueError(f"Unsupported ee_site {ee_site!r}; expected 'beak_tip' or 'grip'")
    site_id = ids[ee_site]
    torso_id = ids["torso"]
    qadr5 = np.asarray(spec.qpos_adr[:5], dtype=np.int64)
    vadr5 = np.asarray(spec.qvel_adr[:5], dtype=np.int64)
    cmd_lo = np.asarray(spec.command_ranges[:, 0], dtype=np.float64)
    cmd_hi = np.asarray(spec.command_ranges[:, 1], dtype=np.float64)
    hard_lo = np.asarray(spec.hard_ranges[:, 0], dtype=np.float64)
    hard_hi = np.asarray(spec.hard_ranges[:, 1], dtype=np.float64)
    u_lo = np.maximum(cmd_lo[:5], hard_lo[:5]) + WBC_UPPER_INSET_RAD
    u_hi = np.minimum(cmd_hi[:5], hard_hi[:5]) - WBC_UPPER_INSET_RAD

    # 1. Load live robot state (first 27 DOFs fit base model even when cargo qpos is 34-D)
    q_live = np.asarray(qpos, dtype=np.float64).copy()
    if q_live.shape[0] < m.nq:
        raise ValueError(f"Expected qpos with >= {m.nq} elements, got {q_live.shape[0]}")
    d.qpos[:] = q_live[: m.nq]
    d.qvel[:] = 0.0
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)

    live_torso_pos = d.xpos[torso_id].copy()
    live_torso_rot = d.xmat[torso_id].reshape(3, 3).copy()
    _, live_pitch, live_yaw = _rot_to_zyx_rpy(live_torso_rot)
    live_com = d.subtree_com[torso_id].copy()
    rf_pos = d.site_xpos[ids["right_foot"]].copy()
    lf_pos = d.site_xpos[ids["left_foot"]].copy()
    foot_mid_xy = 0.5 * (rf_pos[:2] + lf_pos[:2])
    eff_floor_z = float(FLOOR_Z_BASE if floor_z is None else floor_z)
    if floor_z is None:
        eff_floor_z = float(min(rf_pos[2], lf_pos[2]))

    live_com_h = float(live_com[2] - eff_floor_z)
    com_margin_live = compute_com_support_margin(live_com[:2], rf_pos[:2], lf_pos[:2], live_yaw)

    # 2. Resolve frame ("world_stabilized" vs "torso")
    raw_target = np.asarray(cmd.target_pos_xyz, dtype=np.float64)
    if cmd.frame == "torso":
        p_raw_world = live_torso_pos + live_torso_rot @ raw_target
        des_pitch = float(live_pitch + cmd.target_pitch_rad)
        des_yaw = _wrap_angle(live_yaw + float(cmd.target_yaw_rad))
    else:
        p_raw_world = raw_target.copy()
        des_pitch = float(cmd.target_pitch_rad)
        des_yaw = _wrap_angle(float(cmd.target_yaw_rad))
    des_roll = 0.0 if cmd.target_roll_rad is None else float(cmd.target_roll_rad)

    # 3. KMP floor-clearance & support-polygon stability limiter
    p_des = p_raw_world.copy()
    floor_clamped = False
    stability_clamped = False
    reach_saturated = False

    z_min = eff_floor_z + (WBC_PINCH_FLOOR_CLEARANCE_M if cmd.pinch_mode else WBC_FLOOR_CLEARANCE_M)
    if p_des[2] < z_min:
        p_des[2] = z_min
        floor_clamped = True

    cy, sy = math.cos(live_yaw), math.sin(live_yaw)
    dxy_w = p_des[:2] - foot_mid_xy
    dx_e = float(cy * dxy_w[0] + sy * dxy_w[1])
    dy_e = float(-sy * dxy_w[0] + cy * dxy_w[1])

    # Shrink allowed forward/lateral reach when CoM margin is tight or carrying payload
    payload_shrink = 0.06 * min(1.0, float(cmd.payload_mass_kg) / 0.60)
    margin_deficit = max(0.0, float(min_support_margin_m) - com_margin_live)
    margin_scale = max(0.55, 1.0 - 4.0 * margin_deficit) if margin_deficit > 0.0 else 1.0
    eff_max_fwd = max(0.24, (float(max_forward_reach_m) - payload_shrink) * margin_scale)
    eff_max_lat = max(0.16, float(max_lateral_reach_m) * margin_scale)

    dx_clamped = float(np.clip(dx_e, -0.10, eff_max_fwd))
    dy_clamped = float(np.clip(dy_e, -eff_max_lat, eff_max_lat))
    if abs(dx_clamped - dx_e) > 1e-6 or abs(dy_clamped - dy_e) > 1e-6:
        reach_saturated = True
        if margin_deficit > 0.0 or dx_e > eff_max_fwd - 1e-6:
            stability_clamped = True
        p_des[0] = float(foot_mid_xy[0]) + cy * dx_clamped - sy * dy_clamped
        p_des[1] = float(foot_mid_xy[1]) + sy * dx_clamped + cy * dy_clamped
        dx_e, dy_e = dx_clamped, dy_clamped

    if margin_deficit > 0.0:
        stability_clamped = True
        max_pitch_allowed = max(0.15, WBC_TORSO_PITCH_RANGE[1] - 4.5 * margin_deficit)
    else:
        max_pitch_allowed = WBC_TORSO_PITCH_RANGE[1]

    # Desired orientation matrix for beak_tip
    r_des = _rpy_to_rot(des_roll, des_pitch, des_yaw)

    # Task weights: prioritize <1 mm 3D tip position (60.0/m); smoothly strengthen flat-beak pitch
    # orientation weight (0.65 -> 5.00/rad as dx_e drops below 0.375 m during pinch_mode / low hover
    # <0.16 m) so close floor hover stays flat (bp <= 0.50 rad) instead of flipping onto the +0.81 rad
    # nose-down branch, while preserving sub-mm Z accuracy in the naturally flat extended corridor.
    z_rel_target = float(p_des[2] - eff_floor_z)
    if (bool(cmd.pinch_mode) or z_rel_target < 0.16) and dx_e < 0.375:
        close_blend = min(1.0, max(0.0, (0.375 - dx_e) / 0.020))
        w_pitch = 0.65 + 4.35 * close_blend
    else:
        w_pitch = 0.65
    w_pos = 60.0
    w_ori = np.array(
        [
            0.10 if cmd.target_roll_rad is None else 0.60,
            w_pitch,
            0.45,
        ],
        dtype=np.float64,
    )
    w_vec = np.array([w_pos, w_pos, w_pos, w_ori[0], w_ori[1], w_ori[2]], dtype=np.float64)

    # 4. Step A: Coupled 7-DOF whole-body DLS-IK over [com_h, torso_pitch, q_upper_5dof]
    torso_ipos_local = m.body_ipos[torso_id].astype(np.float64).copy()
    fwd_xy = np.array([cy, sy], dtype=np.float64)
    y_torso = np.array([-sy, cy, 0.0], dtype=np.float64)

    # Smart initialization: choose tp~1.05 flat-beak floor-straddle seed when target is low, upright seed when target is high
    if z_rel_target < 0.22:
        h_init = float(np.clip(0.184 + 0.18 * max(0.0, z_rel_target - 0.03), *WBC_COM_HEIGHT_RANGE))
        p_init = float(np.clip(1.05 - 1.1 * max(0.0, z_rel_target - 0.04), WBC_TORSO_PITCH_RANGE[0], max_pitch_allowed))
        q_u_init = np.array(
            [
                float(np.clip(math.atan2(dy_e, max(0.15, dx_e)), u_lo[0], u_hi[0])),
                0.86,
                0.06,
                -1.48,
                float(np.clip(des_roll, u_lo[4], u_hi[4])),
            ],
            dtype=np.float64,
        )
    else:
        h_init = float(np.clip(live_com_h, *WBC_COM_HEIGHT_RANGE))
        p_init = float(np.clip(live_pitch, WBC_TORSO_PITCH_RANGE[0], max_pitch_allowed))
        q_u_init = np.clip(q_live[qadr5].copy(), u_lo, u_hi)

    def _solve_box_dls_step(
        j_full: np.ndarray,
        err_full: np.ndarray,
        u_cur: np.ndarray,
        u_box_lo: np.ndarray,
        u_box_hi: np.ndarray,
        col_reg: np.ndarray,
        rhs_reg: np.ndarray | None = None,
    ) -> np.ndarray:
        """Active-set box-constrained DLS step: locks variables pushing into active bounds."""
        n_var = len(u_cur)
        free = np.ones(n_var, dtype=bool)
        step = np.zeros(n_var, dtype=np.float64)
        for _ in range(n_var):
            if not np.any(free):
                break
            jf = j_full[:, free]
            af = jf.T @ jf + np.diag(col_reg[free])
            rf = jf.T @ err_full
            if rhs_reg is not None:
                rf = rf + rhs_reg[free]
            sf = np.linalg.solve(af, rf)
            step = np.zeros(n_var, dtype=np.float64)
            step[free] = sf
            # Lock any variable already at its limit trying to step further out of bounds
            at_lo = (u_cur <= u_box_lo + 1e-6) & (step < -1e-9)
            at_hi = (u_cur >= u_box_hi - 1e-6) & (step > 1e-9)
            newly_blocked = free & (at_lo | at_hi)
            if not np.any(newly_blocked):
                break
            free[newly_blocked] = False
        return step

    def _run_wb_dls(h0: float, p0: float, qu0: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float, float, int]:
        # On deep floor reaches (z < 0.22 m), keep virtual IK inside the physically realizable
        # balanced knee<=1.92 squat envelope (com_h >= 0.180 m, pitch <= 1.06 rad, cos >= 0.489 > 0.42).
        h_box_lo = max(WBC_COM_HEIGHT_RANGE[0], 0.180) if z_rel_target < 0.22 else WBC_COM_HEIGHT_RANGE[0]
        p_box_hi = min(max_pitch_allowed, 1.06) if z_rel_target < 0.22 else max_pitch_allowed
        u_box_lo = np.concatenate(([h_box_lo, WBC_TORSO_PITCH_RANGE[0]], u_lo))
        u_box_hi = np.concatenate(([WBC_COM_HEIGHT_RANGE[1], p_box_hi], u_hi))
        u_cur = np.clip(np.concatenate(([h0, p0], qu0)), u_box_lo, u_box_hi)
        q_work = q_live[: m.nq].copy()
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)
        q_pref = (
            np.array([0.0, 0.86, 0.06, -1.48, 0.0], dtype=np.float64)
            if z_rel_target < 0.22
            else np.array([0.0, 0.35, -0.05, -0.50, 0.0], dtype=np.float64)
        )
        col_reg = np.array([2.0, 0.6, 0.04, 0.04, 0.04, 0.04, 0.15], dtype=np.float64) + float(damping)
        step_cap = np.array([0.06, 0.20, 0.30, 0.30, 0.25, 0.35, 0.25], dtype=np.float64)

        def _eval_u(u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
            qw = _set_virtual_torso(
                q_work,
                foot_mid_xy=foot_mid_xy,
                floor_z=eff_floor_z,
                yaw_rad=live_yaw,
                com_h=float(u_vec[0]),
                torso_pitch=float(u_vec[1]),
                torso_ipos_local=torso_ipos_local,
                mass=mass,
            )
            qw[qadr5] = u_vec[2:7]
            d.qpos[:] = qw
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            pe = d.site_xpos[site_id].copy()
            re = d.site_xmat[site_id].reshape(3, 3).copy()
            ep = p_des - pe
            eo = _orient_error_world(re, r_des)
            err_w = np.concatenate((ep, eo)) * w_vec
            return pe, re, ep, eo, float(err_w @ err_w)

        p_ee, r_ee, e_pos, e_ori, cost_cur = _eval_u(u_cur)
        iters_used = 0

        for it in range(1, max_iters + 1):
            iters_used = it
            if float(np.linalg.norm(e_pos)) <= tol_pos_m and float(np.linalg.norm(e_ori)) <= 5.0e-3:
                break

            mujoco.mj_jacSite(m, d, jacp, jacr, site_id)
            p_xipos = d.xipos[torso_id].copy()
            _, _, dx_dp, dz_dp = virtual_torso_xipos_offsets(float(u_cur[1]), mass=mass)
            j_pos = np.zeros((3, 7), dtype=np.float64)
            j_ori = np.zeros((3, 7), dtype=np.float64)
            j_pos[:, 0] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            j_pos[:, 1] = np.cross(y_torso, p_ee - p_xipos) + np.array([dx_dp * fwd_xy[0], dx_dp * fwd_xy[1], dz_dp])
            j_ori[:, 1] = y_torso
            j_pos[:, 2:7] = jacp[:, vadr5]
            j_ori[:, 2:7] = jacr[:, vadr5]

            j_full = np.vstack((j_pos, j_ori)) * w_vec[:, None]
            err_full = np.concatenate((e_pos, e_ori)) * w_vec
            rhs_reg = np.zeros(7, dtype=np.float64)
            if z_rel_target < 0.22:
                rhs_reg[0] = 0.40 * (0.184 - u_cur[0])
                rhs_reg[1] = 0.25 * (1.03 - u_cur[1])
            rhs_reg[2:7] = 2.0e-3 * (q_pref - u_cur[2:7])
            step_u = _solve_box_dls_step(j_full, err_full, u_cur, u_box_lo, u_box_hi, col_reg, rhs_reg)

            # Uniform step scaling preserves coupled direction before box projection
            max_ratio = float(np.max(np.abs(step_u) / step_cap))
            if max_ratio > 1.0:
                step_u = step_u / max_ratio

            improved = False
            for alpha in (1.0, 0.5, 0.25, 0.1):
                u_try = np.clip(u_cur + alpha * step_u, u_box_lo, u_box_hi)
                pe_t, re_t, ep_t, eo_t, cost_t = _eval_u(u_try)
                if cost_t < cost_cur - 1e-12:
                    u_cur, p_ee, r_ee, e_pos, e_ori, cost_cur = u_try, pe_t, re_t, ep_t, eo_t, cost_t
                    improved = True
                    break
            if not improved:
                # Restore scratch state to u_cur and terminate cleanly
                p_ee, r_ee, e_pos, e_ori, cost_cur = _eval_u(u_cur)
                break

        pos_err = float(np.linalg.norm(p_des - p_ee))
        return float(u_cur[0]), float(u_cur[1]), u_cur[2:7].copy(), p_ee, r_ee, pos_err, cost_cur, iters_used

    h_wb, p_wb, qu_wb, p_ee_wb, r_ee_wb, err_wb, cost_wb, iters_wb = _run_wb_dls(h_init, p_init, q_u_init)

    # If first seed hit a local minimum (> 2 mm), try complementary squat/stand seed
    if err_wb > 2.0e-3:
        h_alt = 0.184 if h_init > 0.22 else 0.310
        p_alt = min(max_pitch_allowed, 1.05) if p_init < 0.45 else 0.05
        qu_alt = np.array([0.0, 0.86, 0.06, -1.48, 0.0], dtype=np.float64) if h_init > 0.22 else np.zeros(5, dtype=np.float64)
        h2, p2, qu2, pe2, re2, err2, cost2, it2 = _run_wb_dls(h_alt, p_alt, qu_alt)
        if cost2 < cost_wb:
            h_wb, p_wb, qu_wb, p_ee_wb, r_ee_wb, err_wb, cost_wb, iters_wb = (
                h2,
                p2,
                qu2,
                pe2,
                re2,
                err2,
                cost2,
                iters_wb + it2,
            )

    if err_wb > 5.0e-3:
        reach_saturated = True

    # 5. Step B: Live-torso 5-DOF bobbing compensation polish (active-set + monotone line search)
    qu_final = qu_wb
    p_ee_final = p_ee_wb
    r_ee_final = r_ee_wb
    err_final = err_wb
    iters_total = iters_wb
    q_for_grav = _set_virtual_torso(
        q_live[: m.nq].copy(),
        foot_mid_xy=foot_mid_xy,
        floor_z=eff_floor_z,
        yaw_rad=live_yaw,
        com_h=h_wb,
        torso_pitch=p_wb,
        torso_ipos_local=torso_ipos_local,
        mass=mass,
    )
    q_for_grav[qadr5] = qu_wb

    if compensate_live_torso:
        qu_live = np.clip(qu_wb.copy(), u_lo, u_hi)
        q_live_work = q_live[: m.nq].copy()
        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)
        col_reg5 = np.array([0.02, 0.02, 0.02, 0.02, 0.08], dtype=np.float64) + float(damping)
        step_cap5 = np.array([0.30, 0.30, 0.25, 0.35, 0.25], dtype=np.float64)

        def _eval_live(qu_v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
            q_live_work[qadr5] = qu_v
            d.qpos[:] = q_live_work
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            pe = d.site_xpos[site_id].copy()
            re = d.site_xmat[site_id].reshape(3, 3).copy()
            ep = p_des - pe
            eo = _orient_error_world(re, r_des)
            err_w = np.concatenate((ep, eo)) * w_vec
            return pe, re, ep, eo, float(err_w @ err_w)

        def _polish_live(qu_seed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int]:
            qu_c = np.clip(qu_seed.copy(), u_lo, u_hi)
            pe_c, re_c, ep_c, eo_c, cost_c = _eval_live(qu_c)
            used = 0
            for _ in range(20):
                used += 1
                if float(np.linalg.norm(ep_c)) <= tol_pos_m and float(np.linalg.norm(eo_c)) <= 5.0e-3:
                    break
                mujoco.mj_jacSite(m, d, jacp, jacr, site_id)
                j_u = np.vstack((jacp[:, vadr5], jacr[:, vadr5])) * w_vec[:, None]
                err_u = np.concatenate((ep_c, eo_c)) * w_vec
                step_q = _solve_box_dls_step(j_u, err_u, qu_c, u_lo, u_hi, col_reg5)
                max_r = float(np.max(np.abs(step_q) / step_cap5))
                if max_r > 1.0:
                    step_q = step_q / max_r
                improved = False
                for alpha in (1.0, 0.5, 0.25, 0.1):
                    qu_try = np.clip(qu_c + alpha * step_q, u_lo, u_hi)
                    pe_t, re_t, ep_t, eo_t, cost_t = _eval_live(qu_try)
                    if cost_t < cost_c - 1e-12:
                        qu_c, pe_c, re_c, ep_c, eo_c, cost_c = qu_try, pe_t, re_t, ep_t, eo_t, cost_t
                        improved = True
                        break
                if not improved:
                    pe_c, re_c, ep_c, eo_c, cost_c = _eval_live(qu_c)
                    break
            return qu_c, pe_c, re_c, float(np.linalg.norm(p_des - pe_c)), cost_c, used

        _, _, ep_wb_live, _, _ = _eval_live(qu_live)
        err_wb_on_live = float(np.linalg.norm(ep_wb_live))
        near_target_posture = (
            (abs(live_com_h - h_wb) <= 0.090 and abs(live_pitch - p_wb) <= 0.35)
            or (z_rel_target < 0.22 and live_com_h < 0.25 and live_pitch > 0.65)
        )
        # Always polish from live joint state first for branch continuity; switch to the whole-body
        # flat-beak branch cleanly while high (z < 0.18) if live polish is stuck in a nose-down branch.
        qu_live, p_ee_live, r_ee_live, err_live, cost_live, u1 = _polish_live(q_live[qadr5])
        iters_total += u1
        if err_live > 3.0e-3 or (z_rel_target < 0.18 and cost_live > 0.05):
            qu_alt_l, pe_alt_l, re_alt_l, err_alt_l, cost_alt_l, u2 = _polish_live(qu_wb)
            iters_total += u2
            if (cost_alt_l < cost_live and err_alt_l + 2.0e-3 < err_live) or (
                z_rel_target < 0.18 and err_alt_l <= err_live + 1.5e-3 and cost_alt_l < 0.65 * cost_live
            ):
                qu_live, p_ee_live, r_ee_live, err_live, cost_live = qu_alt_l, pe_alt_l, re_alt_l, err_alt_l, cost_alt_l

        # Keep live-torso polish active whenever reachable (<6 mm) OR live torso is in the target posture envelope and polish improves tracking
        if err_live <= max(err_wb + 0.004, 0.006) or (near_target_posture and err_live <= err_wb_on_live + 1e-4):
            q_live_work[qadr5] = qu_live
            qu_final = qu_live
            p_ee_final = p_ee_live
            r_ee_final = r_ee_live
            err_final = err_live
            q_for_grav = q_live_work.copy()

    # 6. Gravity feedforward (supported_torque / kp + payload tip moment)
    d.qpos[:] = q_for_grav
    grav_ff = compute_upper_gravity_feedforward(
        m,
        d,
        spec,
        beak_site_id=site_id,
        payload_mass_kg=float(cmd.payload_mass_kg),
        gravity_comp_scale=float(gravity_comp_scale),
    )

    beak_active_lo = min(-0.02, float(V3_BEAK_MIN_RAD) + WBC_BEAK_ACTIVE_INSET_RAD)
    beak_cmd = (
        0.0
        if abs(float(cmd.beak_aperture_rad)) < 1e-6
        else float(np.clip(cmd.beak_aperture_rad, beak_active_lo, V3_BEAK_MAX_RAD))
    )
    upper_kin = np.zeros(6, dtype=np.float32)
    upper_kin[:5] = qu_final.astype(np.float32)
    upper_kin[5] = np.float32(beak_cmd)

    upper_out = upper_kin.copy()
    upper_out[:5] = np.clip(upper_kin[:5] + grav_ff[:5], u_lo, u_hi).astype(np.float32)
    upper_out[5] = np.float32(beak_cmd)

    # Local foot-stabilized EE coordinates & achieved orientation error
    dxy_ach = p_ee_final[:2] - foot_mid_xy
    ee_local = np.array(
        [
            cy * dxy_ach[0] + sy * dxy_ach[1],
            -sy * dxy_ach[0] + cy * dxy_ach[1],
            p_ee_final[2] - eff_floor_z,
        ],
        dtype=np.float32,
    )
    _, ach_pitch, ach_yaw = _rot_to_zyx_rpy(r_ee_final)
    raw_err = float(np.linalg.norm(p_raw_world - p_ee_final))

    return BeakIKResult(
        target_com_height=float(h_wb),
        target_torso_pitch=float(p_wb),
        upper_6dof=upper_out,
        upper_6dof_kinematic=upper_kin,
        gravity_ff_rad=grav_ff,
        beak_ee_pos_world=p_ee_final.astype(np.float32),
        beak_ee_pos_local=ee_local,
        beak_ee_err_m=float(err_final),
        raw_target_err_m=float(raw_err),
        beak_pitch_err_rad=abs(_wrap_angle(ach_pitch - des_pitch)),
        beak_yaw_err_rad=abs(_wrap_angle(ach_yaw - des_yaw)),
        reach_saturated=bool(reach_saturated),
        stability_clamped=bool(stability_clamped),
        floor_clamped=bool(floor_clamped),
        com_support_margin_m=float(com_margin_live),
        iterations=int(iters_total),
    )
