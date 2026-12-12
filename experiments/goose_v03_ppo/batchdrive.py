"""The frozen Goose R3 direct-drive limits for float32 MuJoCo Warp worlds."""
import numpy as np
import torch
import warp as wp

from .plant import drive_library, make_drive

wp.set_module_options({"enable_backward": False, "fuse_fp": False, "fast_math": False})

F = wp.float64
Vec18 = wp.types.vector(length=18, dtype=wp.float64)
V2 = wp.vec2d

# Warp literals default to float32. Materialize nonexact constants in float64.
PITCH_TORQUE_PER_AMP = wp.constant(wp.float64(.11 * 36. * .7))
ROLL_TORQUE_PER_AMP = wp.constant(wp.float64(.127 * 10. * .7))
HR_RATED_PHASE = wp.constant(wp.float64(4.11))
HR_PEAK_PHASE = wp.constant(wp.float64(19.85))
HR_EFFICIENCY = wp.constant(wp.float64(0.85))
HR_COPPER_COEFF = wp.constant(wp.float64(3.024))
PITCH_COPPER_COEFF = wp.constant(wp.float64(3 * 1.4 * 1.8))
ROLL_COPPER_COEFF = wp.constant(wp.float64(3 * 1.4 * 2.2))
ANKLE_EFFICIENCY = wp.constant(wp.float64(0.7))
MOTOR_EFFICIENCY = wp.constant(wp.float64(0.9))
CONVERTER_LOSS_COEFF = wp.constant(wp.float64(0.014))
SOURCE_V = wp.constant(wp.float64(22.4))
SOURCE_V_SQUARED = wp.constant(wp.float64(22.4 ** 2))
FOUR_HOT_PATH_OHM = wp.constant(wp.float64(0.1))
HR_GUARD_CAP = wp.constant(wp.float64(11.199995))
PACK_CONVERTER_EFFICIENCY = wp.constant(wp.float64(0.91))
MIN_MOTOR_V = wp.constant(wp.float64(21.9))
VOLTAGE_MARGIN = wp.constant(wp.float64(0.2))
LOWER_SOURCE_V = wp.constant(wp.float64(22.375))
HOT_PATH_OHM = wp.constant(wp.float64(0.025))
POWER_DIVISION_FLOOR = wp.constant(wp.float64(1e-09))
POWER_GUARD_MARGIN = wp.constant(wp.float64(0.0005))
HR_SUPPLY_CAP = wp.constant(wp.float64(11.2))
STANDSTILL_HEAT_FACTOR = wp.constant(wp.float64(2.0 ** .5))
STANDSTILL_SPEED = wp.constant(wp.float64(.2))
HEAT_THRESHOLD = wp.constant(wp.float64(.85))


@wp.struct
class Parameters:
    qadr: wp.array(dtype=wp.int32)
    dadr: wp.array(dtype=wp.int32)
    joint: wp.array2d(dtype=wp.float64)
    curve: wp.array3d(dtype=wp.float64)
    curve_size: wp.array(dtype=wp.int32)
    hr: wp.array(dtype=wp.int32)
    ankles: wp.array2d(dtype=wp.int32)
    history_decay: wp.array(dtype=wp.float64)
    heat_decay: wp.float64
    pack_cap: wp.float64
    local_current: wp.float64
    aux_a: wp.float64


@wp.struct
class State:
    thermal: wp.array2d(dtype=wp.float64)
    accumulator: wp.array2d(dtype=wp.float64)
    history: wp.array3d(dtype=wp.float64)
    motor_v: wp.array2d(dtype=wp.float64)
    count: wp.array(dtype=wp.int32)
    armed: wp.array(dtype=wp.bool)
    reduced: wp.array(dtype=wp.bool)
    recover_count: wp.array(dtype=wp.int32)
    pending: wp.array(dtype=wp.bool)
    invalid: wp.array(dtype=wp.bool)
    speed: wp.array2d(dtype=wp.float64)
    envelope: wp.array2d(dtype=wp.float64)
    sent: wp.array2d(dtype=wp.float32)
    local_cap: wp.array2d(dtype=wp.float64)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __double2float_rz(command);
#else
    union { float value; unsigned int bits; } nearest;
    nearest.value = static_cast<float>(command);
    if (fabs(static_cast<double>(nearest.value)) > fabs(command)) {
        --nearest.bits;
    }
    return nearest.value;
#endif
""")
def _toward_zero(command: wp.float64) -> wp.float32: ...


@wp.func
def _curve(p: Parameters, joint: int, speed: F) -> F:
    x = wp.abs(speed) * p.joint[joint, 5] / p.joint[joint, 6]
    right = p.curve_size[joint] - 1
    for k in range(1, p.curve_size[joint]):
        if x < p.curve[joint, k, 0]:
            right = k
            break
    y = p.curve[joint, right, 1]
    if x < p.curve[joint, right, 0]:
        left = right - 1
        y = p.curve[joint, left, 1] + p.curve[joint, right, 2] * (x - p.curve[joint, left, 0])
    return y


@wp.func
def _phase(tau: F) -> F:
    t = wp.abs(tau)
    if t <= F(12.0):
        return t * (HR_RATED_PHASE / F(12.0))
    return HR_RATED_PHASE + ((HR_PEAK_PHASE - HR_RATED_PHASE) / F(28.0)) * (t - F(12.0))


@wp.func
def _hip_current(tau: F, speed: F) -> F:
    phase = _phase(tau)
    return (wp.max(F(0.0), tau * speed) / HR_EFFICIENCY + HR_COPPER_COEFF * (phase * phase) + F(5.0)) / F(36.0)


@wp.func
def _leg_power(tau: V2, speed: V2) -> F:
    pitch = tau[0] / PITCH_TORQUE_PER_AMP
    roll = tau[1] / ROLL_TORQUE_PER_AMP
    copper = PITCH_COPPER_COEFF * (pitch * pitch) + ROLL_COPPER_COEFF * (roll * roll)
    mech = wp.max(F(0.0), tau[0] * speed[0]) + wp.max(F(0.0), tau[1] * speed[1])
    motor = (mech / ANKLE_EFFICIENCY + copper + F(24.0)) / MOTOR_EFFICIENCY
    loss = motor / F(22.0)
    return motor + CONVERTER_LOSS_COEFF * (loss * loss)


@wp.func
def _voltage(watts: F) -> F:
    return (SOURCE_V + wp.sqrt(SOURCE_V_SQUARED - FOUR_HOT_PATH_OHM * watts)) / F(2.0)


@wp.func
def _leg_gain(tau: V2, speed: V2, cap: F) -> F:
    if _leg_power(tau, speed) <= cap:
        return F(1.0)
    if _leg_power(V2(F(0.0)), speed) > cap:
        return F(0.0)
    low = F(0.0)
    high = F(1.0)
    for _ in range(32):
        mid = (low + high) * F(.5)
        if _leg_power(tau * mid, speed) <= cap:
            low = mid
        else:
            high = mid
    return low


@wp.func
def _hip_gain(tau: F, speed: F) -> F:
    cap = HR_GUARD_CAP
    if _hip_current(tau, speed) <= cap:
        return F(1.0)
    low = F(0.0)
    high = F(1.0)
    for _ in range(32):
        mid = (low + high) * F(.5)
        if _hip_current(tau * mid, speed) <= cap:
            low = mid
        else:
            high = mid
    return low


@wp.func
def _pack_draw(gain: F, left: V2, right: V2, lv: V2, rv: V2, leg_gain: V2,
               hr: V2, hv: V2, hip_gain: V2) -> F:
    left_w = _leg_power(left * (gain * leg_gain[0]), lv)
    right_w = _leg_power(right * (gain * leg_gain[1]), rv)
    legs = left_w * SOURCE_V / _voltage(left_w) + right_w * SOURCE_V / _voltage(right_w)
    hips = (_hip_current((hr[0] * gain) * hip_gain[0], hv[0]) +
            _hip_current((hr[1] * gain) * hip_gain[1], hv[1]))
    return legs / PACK_CONVERTER_EFFICIENCY + F(36.0) * hips


@wp.func
def _pack_gain(cap: F, left: V2, right: V2, lv: V2, rv: V2, leg: V2,
               hr: V2, hv: V2, hip: V2) -> F:
    if _pack_draw(F(1.0), left, right, lv, rv, leg, hr, hv, hip) <= cap:
        return F(1.0)
    low = F(0.0)
    high = F(1.0)
    for _ in range(32):
        mid = (low + high) * F(.5)
        if _pack_draw(mid, left, right, lv, rv, leg, hr, hv, hip) <= cap:
            low = mid
        else:
            high = mid
    return low


@wp.func
def _local_limit(voltage: F, current_cap: F) -> F:
    current = current_cap * wp.clamp((voltage - MIN_MOTOR_V) / VOLTAGE_MARGIN, F(0.0), F(1.0))
    return wp.min(F(450.0), current * (LOWER_SOURCE_V - current * HOT_PATH_OHM))


@wp.kernel
def _apply(p: Parameters, s: State, qpos: wp.array2d(dtype=wp.float32),
           qvel: wp.array2d(dtype=wp.float32), targets: wp.array2d(dtype=wp.float32),
           ctrl: wp.array2d(dtype=wp.float32), leg_guard_gain: wp.array2d(dtype=wp.float64),
           pack_guard_gain: wp.array(dtype=wp.float64)):
    world = wp.tid()
    bad = s.invalid[world] or s.pending[world]
    left_v = s.motor_v[world, 0]
    right_v = s.motor_v[world, 1]
    armed = s.armed[world]
    # At a fixed 36 V, a fault disarms permanently until reset and armed
    # worlds are always in reduced mode. The constructor's 39 V update arms.
    if (not wp.isfinite(left_v) or not wp.isfinite(right_v) or
            wp.min(left_v, right_v) < MIN_MOTOR_V):
        armed = False
        s.reduced[world] = True
        s.recover_count[world] = 0
    if armed:
        s.reduced[world] = True
        s.recover_count[world] = 0
    s.armed[world] = armed
    s.pending[world] = True
    caps = V2(F(0.0))
    if armed:
        caps = V2(_local_limit(left_v, p.local_current), _local_limit(right_v, p.local_current))
    s.local_cap[world, 0] = caps[0]
    s.local_cap[world, 1] = caps[1]

    torque = Vec18(F(0.0))
    speed = Vec18(F(0.0))
    work = F(0.0)
    for j in range(18):
        v = F(qvel[world, p.dadr[j]])
        q = F(qpos[world, p.qadr[j]])
        goal = F(targets[world, j])
        if not wp.isfinite(v) or not wp.isfinite(q) or not wp.isfinite(goal):
            bad = True
            v = F(0.0)
            q = F(0.0)
            goal = F(0.0)
        target = wp.clamp(goal, p.joint[j, 0], p.joint[j, 1])
        raw = p.joint[j, 2] * (target - q) - p.joint[j, 3] * v
        limit = _curve(p, j, v)
        if s.thermal[world, j] >= HEAT_THRESHOLD:
            limit = wp.min(limit, p.joint[j, 4])
        tau = wp.clamp(raw, -limit, limit)
        speed[j] = v
        torque[j] = tau
        work += wp.max(F(0.0), tau * v)
        s.speed[world, j] = v
        s.envelope[world, j] = limit

    leg = V2(F(0.0))
    pack = F(0.0)
    if armed and not bad:
        global_gain = wp.min(F(1.0), F(750.0) / wp.max(work, POWER_DIVISION_FLOOR))
        for j in range(18):
            torque[j] *= global_gain
        lp = p.ankles[0, 0]
        lr = p.ankles[0, 1]
        rp = p.ankles[1, 0]
        rr = p.ankles[1, 1]
        lh = p.hr[0]
        rh = p.hr[1]
        left = V2(torque[lp], torque[lr])
        right = V2(torque[rp], torque[rr])
        lv = V2(speed[lp], speed[lr])
        rv = V2(speed[rp], speed[rr])
        hr = V2(torque[lh], torque[rh])
        hv = V2(speed[lh], speed[rh])
        leg = V2(_leg_gain(left, lv, wp.max(F(0.0), caps[0] - POWER_GUARD_MARGIN)),
                 _leg_gain(right, rv, wp.max(F(0.0), caps[1] - POWER_GUARD_MARGIN)))
        hip = V2(_hip_gain(hr[0], hv[0]), _hip_gain(hr[1], hv[1]))
        pack = _pack_gain(wp.max(F(0.0), p.pack_cap - POWER_GUARD_MARGIN), left, right, lv, rv, leg, hr, hv, hip)
        torque[lp] *= leg[0] * pack
        torque[lr] *= leg[0] * pack
        torque[rp] *= leg[1] * pack
        torque[rr] *= leg[1] * pack
        torque[lh] *= hip[0] * pack
        torque[rh] *= hip[1] * pack
    else:
        torque = Vec18(F(0.0))
    pack_guard_gain[world] = pack
    leg_guard_gain[world, 0] = leg[0]
    leg_guard_gain[world, 1] = leg[1]
    for j in range(18):
        command = _toward_zero(torque[j])
        ctrl[world, j] = command
        s.sent[world, j] = command
    s.invalid[world] = bad


@wp.kernel
def _observe(p: Parameters, s: State, actual: wp.array2d(dtype=wp.float32)):
    world = wp.tid()
    bad = s.invalid[world] or not s.pending[world]
    left_hip = p.hr[0]
    right_hip = p.hr[1]
    if not bad:
        for j in range(18):
            a = actual[world, j]
            if a != s.sent[world, j] or wp.abs(F(a)) > s.envelope[world, j]:
                bad = True
    s.pending[world] = False
    if bad:
        s.invalid[world] = True
        return

    leg_source = F(0.0)
    hip_supply = F(0.0)
    for side in range(2):
        pitch = p.ankles[side, 0]
        roll = p.ankles[side, 1]
        motor_w = _leg_power(V2(F(actual[world, pitch]), F(actual[world, roll])),
                             V2(s.speed[world, pitch], s.speed[world, roll]))
        volts = _voltage(motor_w)
        s.motor_v[world, side] = volts
        leg_source += motor_w * SOURCE_V / volts
        hr = p.hr[side]
        supply = _hip_current(F(actual[world, hr]), s.speed[world, hr])
        hip_supply += supply
        if s.armed[world] and (motor_w > s.local_cap[world, side] or supply > HR_SUPPLY_CAP):
            bad = True
    pack_a = leg_source / PACK_CONVERTER_EFFICIENCY / F(36.0) + hip_supply + p.aux_a
    if s.armed[world] and (pack_a - p.aux_a) * F(36.0) > p.pack_cap:
        bad = True

    count = s.count[world] + 1
    for j in range(18):
        tau = F(actual[world, j])
        cont = p.joint[j, 4]
        standstill = F(1.0)
        if wp.abs(s.speed[world, j]) < STANDSTILL_SPEED:
            standstill = STANDSTILL_HEAT_FACTOR
        load = tau / cont
        factor = F(1.0)
        if j == left_hip or j == right_hip:
            side = 0
            if j == right_hip:
                side = 1
            ratio = _phase(tau) / _phase(cont)
            load = (cont * ratio * wp.sqrt(standstill)) / cont
            for h in range(3):
                decay = p.history_decay[h]
                s.history[world, h, side] = (decay * s.history[world, h, side] +
                                             (F(1.0) - decay) * (ratio * ratio) * standstill)
        elif p.joint[j, 7] != F(0.0):
            factor = standstill
        accum = s.accumulator[world, j] + (load * load) * factor
        if count == 4:
            s.thermal[world, j] = (p.heat_decay * s.thermal[world, j] +
                                    (F(1.0) - p.heat_decay) * accum / F(4.0))
            accum = F(0.0)
        s.accumulator[world, j] = accum
    if count == 4:
        count = 0
    s.count[world] = count
    s.invalid[world] = bad


class BatchDrive:
    """Run apply and observe around each 5 ms solver step on the current Warp stream."""

    def __init__(self, model, mass, nworld, device):
        d = make_drive(mass, model, False)
        official = drive_library(mass)
        if d.groups or d.dt != .005 or not d.conservative or official.PACK_V != 36.:
            raise ValueError("BatchDrive requires the frozen conservative R3 direct-drive controller")
        if not np.all(model.actuator_gear[:, 0] == 1.) or np.any(model.actuator_gear[:, 1:] != 0.):
            raise ValueError("BatchDrive requires unit actuator gear")
        self.device = wp.get_device(device)
        self.nworld = nworld
        self.mass = mass
        self.parameters = p = Parameters()
        self.state = State()
        self._tensors = {}

        def upload(value, dtype):
            return wp.array(np.ascontiguousarray(value), dtype=dtype, device=self.device)

        p.qadr = upload(d.qadr, wp.int32)
        p.dadr = upload(d.dadr, wp.int32)
        p.hr = upload(d.hr, wp.int32)
        p.ankles = upload(d.ankle_indices, wp.int32)
        p.history_decay = upload(np.exp(-d.dt / np.array([10., 30., 60.])), F)
        p.heat_decay = np.exp(-4. * d.dt / d.thermal_tau)
        p.aux_a = d.aux_a
        _, shared = d.budget.update(official.PACK_V, [official.SOURCE_LOW_V] * 2,
                                    d.motor_v, d.aux_a, d.available_pack_a)
        p.pack_cap = shared / official.ETA
        p.local_current = min(10., max(0., (official.SOURCE_LOW_V - .025 - 22.10) / official.HOT_PATH_OHM))

        joint = np.column_stack((d.ranges, d.kp, d.kd, d.cont, np.ones((18, 2)), np.zeros(18)))
        curves = np.zeros((18, 6, 3))
        sizes = np.zeros(18, dtype=np.int32)
        for j, name in enumerate(d.names):
            if j in d.direct:
                knots = official.direct_curve(name)
                knots[:, 0] *= 22 / 24
            elif name in official.OEM:
                rated, rpm, unloaded = official.OEM[name]
                knots = np.column_stack((np.array([0., rpm, unloaded]) * np.pi / 30, [rated, rated, 0.]))
            else:
                motor = (official.Motor(27., 9., 36., 112., 48.) if j in d.hr
                         else official.MOTORS[d.motor_keys[j]])
                voltage = d.voltage if motor.rated_v == 48. else motor.rated_v
                if j in d.hr:
                    voltage = official.PACK_V
                joint[j, 5:7] = [30. / np.pi, min(voltage / motor.rated_v, 1.)]
                knots = np.array([[0., motor.peak], [motor.rated_rpm, motor.rated], [motor.free_rpm, 0.]])
            sizes[j] = len(knots)
            curves[j, :len(knots), :2] = knots
            curves[j, 1:len(knots), 2] = np.diff(knots[:, 1]) / np.diff(knots[:, 0])
        for key in ("rs00", "rs05", "rs06", "dm_j4340p_2ec_v1_1"):
            joint[d.individual_motor.get(key, np.zeros(0, dtype=int)), 7] = 1.
        p.joint = upload(joint, F)
        p.curve = upload(curves, F)
        p.curve_size = upload(sizes, wp.int32)

        self._initial = {"motor_v": float(official.SOURCE_LOW_V), "armed": True, "reduced": True}
        shapes = {"thermal": (18,), "accumulator": (18,), "history": (3, 2), "motor_v": (2,),
                  "count": (), "armed": (), "reduced": (), "recover_count": (), "pending": (),
                  "invalid": (), "speed": (18,), "envelope": (18,), "sent": (18,), "local_cap": (2,)}
        bool_names = {"armed", "reduced", "pending", "invalid"}
        count_names = {"count", "recover_count"}
        for name, trailing in shapes.items():
            dtype = F
            if name in bool_names:
                dtype = wp.bool
            elif name in count_names:
                dtype = wp.int32
            elif name == "sent":
                dtype = wp.float32
            array = wp.full((nworld, *trailing), self._initial.get(name, 0), dtype=dtype, device=self.device)
            setattr(self.state, name, array)
            self._tensors[name] = wp.to_torch(array)
        self._reset_values = {
            name: tuple(torch.full((), self._reset_value(name, hot), dtype=tensor.dtype, device=tensor.device)
                        for hot in (False, True))
            for name, tensor in self._tensors.items()
        }
        self.thermal = self._tensors["thermal"]
        self.invalid = self._tensors["invalid"]
        self.ctrl = self._tensors["sent"]
        # Read-only solve telemetry. This has no role in integration or snapshots.
        self.leg_guard_gain_wp = wp.zeros((nworld, 2), dtype=F, device=self.device)
        self.pack_guard_gain_wp = wp.zeros(nworld, dtype=F, device=self.device)

    def apply(self, qpos_wp, qvel_wp, targets_wp, ctrl_wp):
        wp.launch(_apply, self.nworld, inputs=[self.parameters, self.state, qpos_wp, qvel_wp, targets_wp],
                  outputs=[ctrl_wp, self.leg_guard_gain_wp, self.pack_guard_gain_wp], device=self.device, block_dim=32)

    def observe(self, actuator_force_wp):
        wp.launch(_observe, self.nworld, inputs=[self.parameters, self.state, actuator_force_wp],
                  device=self.device, block_dim=32)

    def _selection(self, indices):
        if indices is None:
            return slice(None)
        if isinstance(indices, slice):
            return indices
        indices = torch.as_tensor(indices, device=self.thermal.device)
        return indices if indices.dtype == torch.bool else indices.long()

    def _reset_value(self, name, hot):
        if name in ("thermal", "history"):
            return .5 if hot else 0.
        return self._initial.get(name, 0)

    def reset(self, indices=None, hot=False):
        """Reset all worlds or indexed worlds, initializing heat to .5 if hot."""
        selected = self._selection(indices)
        for name, tensor in self._tensors.items():
            if isinstance(selected, torch.Tensor) and selected.dtype == torch.bool:
                mask = selected.view((self.nworld,) + (1,) * (tensor.ndim - 1))
                torch.where(mask, self._reset_values[name][int(hot)], tensor, out=tensor)
            else:
                tensor[selected] = self._reset_value(name, hot)

    def snapshot(self, indices=None):
        selected = self._selection(indices)
        return {name: tensor[selected].clone() for name, tensor in self._tensors.items()}

    def restore(self, snapshot, indices=None):
        if snapshot.keys() != self._tensors.keys():
            raise ValueError("Incomplete BatchDrive snapshot")
        selected = self._selection(indices)
        for name, tensor in self._tensors.items():
            tensor[selected] = snapshot[name].to(device=tensor.device, dtype=tensor.dtype)
