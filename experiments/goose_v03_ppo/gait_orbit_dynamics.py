"""Local single-tick derivatives of the official native gait dynamics."""

import mujoco as mj
import numpy as np

from .plant import NativeWorld, STATE


def _vector(value, size, name):
    array = np.ascontiguousarray(value, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite coordinates")
    return array


def state_error(model, qpos, qvel, reference_qpos, reference_qvel):
    """Return current-minus-reference position tangent and velocity error."""
    qpos = _vector(qpos, model.nq, "qpos")
    qvel = _vector(qvel, model.nv, "qvel")
    reference_qpos = _vector(reference_qpos, model.nq, "reference_qpos")
    reference_qvel = _vector(reference_qvel, model.nv, "reference_qvel")
    error = np.empty(2 * model.nv, dtype=np.float64)
    mj.mj_differentiatePos(model, error[:model.nv], 1., reference_qpos, qpos)
    error[model.nv:] = qvel - reference_qvel
    return error


def linearize(world, snapshot, target18, next_qpos, next_qvel, state_scale,
              action_indices, action_scale, epsilon=.008):
    """Return normalized A/B of one exact 20 ms native step and baseline parity.

    State scales order the MuJoCo position tangent followed by qvel. Action
    scales can be supplied for the chosen axes or for all 18 in native order.
    A saturated command uses the actual remaining normalized perturbation.
    """
    model = world.model
    nv = model.nv
    target = _vector(target18, 18, "target18")
    reference_qpos = _vector(next_qpos, model.nq, "next_qpos")
    reference_qvel = _vector(next_qvel, nv, "next_qvel")
    scales = _vector(state_scale, 2 * nv, "state_scale")
    indices = np.asarray(action_indices)
    if (indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu")
            or np.any(indices < 0) or np.any(indices >= len(target))
            or len(np.unique(indices)) != len(indices)):
        raise ValueError("action_indices must contain unique native actuator indices")
    indices = indices.astype(np.intp)
    requested_scale = np.asarray(action_scale)
    if requested_scale.shape == target.shape:
        requested_scale = requested_scale[indices]
    action_scales = _vector(requested_scale, len(indices), "action_scale")
    if (np.any(scales <= 0.) or np.any(action_scales <= 0.)
            or not np.isfinite(epsilon) or epsilon <= 0.):
        raise ValueError("Perturbation scales and epsilon must be finite and positive")

    shadow = NativeWorld(world.mass, snapshot["hot"], model=model)
    lower, upper = shadow.spec.command_ranges.T
    shadow.restore(snapshot)
    shadow.step(target)
    parity = float(max(np.max(np.abs(shadow.data.qpos - reference_qpos)),
                       np.max(np.abs(shadow.data.qvel - reference_qvel))))
    if not np.isfinite(parity) or parity > 1.e-9:
        raise RuntimeError(f"Native one-tick baseline differs from the supplied next state ({parity:.9g})")

    def output_error():
        return state_error(model, shadow.data.qpos, shadow.data.qvel,
                           reference_qpos, reference_qvel) / scales

    data = shadow.data
    perturbation = np.zeros(nv, dtype=np.float64)
    integration = np.empty(mj.mj_stateSize(model, STATE), dtype=np.float64)

    def state_output(axis, delta):
        shadow.restore(snapshot)
        if axis < nv:
            perturbation[axis] = delta
            mj.mj_integratePos(model, data.qpos, perturbation, 1.)
            perturbation[axis] = 0.
        else:
            data.qvel[axis - nv] += delta
        # Recompute geometry at the perturbed pose while leaving the official
        # solver warm-start and all other integration fields at their inputs.
        mj.mj_getState(model, data, integration, STATE)
        shadow.forward()
        mj.mj_setState(model, data, integration, STATE)
        shadow.step(target)
        return output_error()

    A = np.empty((2 * nv, 2 * nv), dtype=np.float64)
    for axis, scale in enumerate(scales):
        step = epsilon * scale
        A[:, axis] = (state_output(axis, step) - state_output(axis, -step)) / (2. * epsilon)

    def action_output(axis, value):
        command = target.copy()
        command[axis] = value
        shadow.restore(snapshot)
        shadow.step(command)
        return output_error()

    B = np.empty((2 * nv, len(indices)), dtype=np.float64)
    for k, (axis, scale) in enumerate(zip(indices, action_scales, strict=True)):
        lo, hi = np.clip(target[axis] + np.array([-1., 1.]) * (epsilon * scale),
                         lower[axis], upper[axis])
        normalized_span = (hi - lo) / scale
        if normalized_span == 0.:
            raise ValueError(f"Perturbation has no representable command interval for axis {axis}")
        B[:, k] = (action_output(axis, hi) - action_output(axis, lo)) / normalized_span
    return A, B, parity
