"""Build a periodic light/heavy MJWarp model from the compiled R3 endpoints."""

import numpy as np

from .plant import source_identity


INERTIAL_FIELDS = ("body_mass", "body_inertia", "body_ipos", "body_iquat")
DERIVED_FIELDS = (
    "body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0", "light_poscom0",
)
# MJWarp omits the native BVH and dof_M0 arrays. Its fixed dof_length is read by sleep.
HOST_OR_SLEEP_FIELDS = {"bvh_aabb", "dof_M0", "dof_length"}
# set_const writes these shared fields even though the compiled variants agree.
# The delivered model has no tendons.
SHARED_CONSTANTS = (
    "eq_data", "actuator_biasprm", "light_pos0", "light_dir0",
    "cam_pos0", "cam_poscom0", "cam_mat0",
)
DRIVE_PARAMETERS = (
    "qadr", "dadr", "joint", "curve", "curve_size", "hr", "ankles",
    "history_decay", "heat_decay", "pack_cap", "local_current", "aux_a",
)


def validate_endpoint_models(light, heavy):
    varied = {name for name in dir(light)
              if isinstance(getattr(light, name), np.ndarray)
              and not np.array_equal(getattr(light, name), getattr(heavy, name))}
    expected = set(INERTIAL_FIELDS + DERIVED_FIELDS) | HOST_OR_SLEEP_FIELDS
    if varied != expected:
        raise ValueError(f"Unexpected compiled R3 array differences: {sorted(varied ^ expected)}")
    stats = {name for name in dir(light.stat) if not name.startswith("_")
             and not np.array_equal(getattr(light.stat, name), getattr(heavy.stat, name))}
    if stats != {"meaninertia", "meanmass", "meansize"}:
        raise ValueError(f"Unexpected compiled R3 statistic differences: {sorted(stats)}")
    if any(not np.array_equal(getattr(light.opt, name), getattr(heavy.opt, name))
           for name in dir(light.opt) if not name.startswith("_")):
        raise ValueError("Mixed R3 requires identical light and heavy solver options")
    if light.ntendon or heavy.ntendon:
        raise ValueError("Mixed R3 model constants require the delivered tendon-free topology")


def install_mixed_model(group, heavy):
    """Install the compiled endpoints as even/odd model rows before capture."""
    from .batchdrive import BatchDrive

    if group.mass != "light" or group.count % 2 or group._warmed or group.graph is not None:
        raise ValueError("Mixed R3 requires an unused, even-sized light CudaGroup")
    light = group.model
    validate_endpoint_models(light, heavy)
    wp, mjw = group.wp, group.mjw
    if group.wmodel.opt.enableflags & mjw.EnableBit.SLEEP:
        raise ValueError("Mixed R3 requires the delivered sleep-off option")
    if any(hasattr(group.wmodel, name) for name in ("bvh_aabb", "dof_M0")):
        raise ValueError("The pinned MJWarp model fields changed")
    if source_identity("light")["drive.py"] != source_identity("heavy")["drive.py"]:
        raise ValueError("Mixed R3 requires a shared official drive")

    fields = INERTIAL_FIELDS + DERIVED_FIELDS
    with group.stream():
        heavy_drive = BatchDrive(heavy, "heavy", 1, str(group.device))
        for name in DRIVE_PARAMETERS:
            a, b = (getattr(driver.parameters, name) for driver in (group.driver, heavy_drive))
            if isinstance(a, wp.array):
                a, b = a.numpy(), b.numpy()
            if not np.array_equal(a, b):
                raise ValueError(f"Light and heavy BatchDrive parameters differ in {name}")

        compiled = group.wmodel, mjw.put_model(heavy)
        model = mjw.put_model(light, batch_sizes={name: 2 for name in fields})
        official = {
            name: np.concatenate([getattr(row, name).numpy() for row in compiled], axis=0)
            for name in fields
        }
        meaninertia = np.array([row.stat.meaninertia for row in (light, heavy)], dtype=np.float32)
        model.stat.meaninertia = wp.array(meaninertia, dtype=wp.float32, device=str(group.device))
        for name, values in official.items():
            field = getattr(model, name)
            wp.copy(field, wp.array(values, dtype=field.dtype, device=field.device))
        for name in SHARED_CONSTANTS:
            np.testing.assert_array_equal(getattr(compiled[0], name).numpy(),
                                          getattr(compiled[1], name).numpy(), err_msg=name)

        # Recompute once on the two distinct inertial rows. MJWarp's float32
        # constants and qpos0 anchor bake differ from the native R3 compilation.
        # The final training model uses the actual compiled values in both rows.
        calibration = mjw.make_data(light, nworld=2, nconmax=64, njmax=320)
        mjw.set_const(model, calibration, restore=False)
        for name in INERTIAL_FIELDS:
            np.testing.assert_array_equal(getattr(model, name).numpy(), official[name], err_msg=name)
        for name in DERIVED_FIELDS:
            field = getattr(model, name)
            if not np.isfinite(field.numpy()).all():
                raise ValueError(f"Nonfinite MJWarp calibration in {name}")
            wp.copy(field, wp.array(official[name], dtype=field.dtype, device=field.device))
        if not np.isfinite(model.stat.meaninertia.numpy()).all():
            raise ValueError("Nonfinite MJWarp meaninertia calibration")
        wp.copy(model.stat.meaninertia, wp.array(meaninertia, dtype=wp.float32, device=str(group.device)))
        for name in SHARED_CONSTANTS:
            wp.copy(getattr(model, name), getattr(compiled[0], name))

        for name, values in official.items():
            np.testing.assert_array_equal(getattr(model, name).numpy(), values, err_msg=name)
        np.testing.assert_array_equal(model.stat.meaninertia.numpy(), meaninertia)
        for name in SHARED_CONSTANTS:
            np.testing.assert_array_equal(getattr(model, name).numpy(),
                                          getattr(compiled[0], name).numpy(), err_msg=name)
        group.wmodel = model
