"""Solve-time Warp sensors for StandupFastWorld (imported lazily after gpu.CudaGroup init)."""

from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import ContactType
import numpy as np
import warp as wp

from ...fast_sensors import Contacts, FastSensors
from ...plant import SUBSTEPS

wp.set_module_options({
    "enable_backward": False,
    "fuse_fp": False,
    "fast_math": False,
    "deterministic_max_records": 0,
})

CONSTRAINT = wp.constant(int(ContactType.CONSTRAINT))


@wp.struct
class StandupGeometry:
    floor: int
    geom_role: wp.array(dtype=int)  # 0=head, 1=bill/beak, 2=other, 3=left_foot, 4=right_foot
    torso_body: int
    head_body: int
    beak_site: int


@wp.struct
class StandupReadings:
    head_bill_force: wp.array2d(dtype=float)
    other_force: wp.array2d(dtype=float)
    torso_xipos_z: wp.array2d(dtype=float)
    head_z: wp.array2d(dtype=float)


@wp.kernel
def _standup_before(readings: StandupReadings, substep: int):
    world = wp.tid()
    readings.head_bill_force[world, substep] = 0.0
    readings.other_force[world, substep] = 0.0
    readings.torso_xipos_z[world, substep] = 0.0
    readings.head_z[world, substep] = 0.0


@wp.kernel
def _collect_standup_contacts(
    sgeom: StandupGeometry,
    sreadings: StandupReadings,
    nworld: int,
    cone: int,
    contacts: Contacts,
    nacon: wp.array(dtype=int),
    nefc: wp.array(dtype=int),
    njmax: int,
    efc_force: wp.array2d(dtype=float),
    substep: int,
):
    cid = wp.tid()
    if cid >= nacon[0] or (contacts.type[cid] & CONSTRAINT) == 0:
        return
    world = contacts.worldid[cid]
    if world < 0 or world >= nworld:
        return
    pair = contacts.geom[cid]
    if pair[0] < 0 or pair[1] < 0:
        return
    if pair[0] != sgeom.floor and pair[1] != sgeom.floor:
        return

    direction = float(1.0)
    other = pair[1]
    if pair[1] == sgeom.floor:
        direction = -1.0
        other = pair[0]

    row = contacts.efc_address[cid, 0]
    if row < 0 or row >= njmax or nefc[world] > njmax:
        return

    reaction = contact_force_fn(
        cone,
        contacts.frame,
        contacts.friction,
        contacts.dim,
        contacts.efc_address,
        contacts.adhesion,
        efc_force,
        njmax,
        nacon,
        world,
        cid,
        False,
    )
    vertical_force = direction * (wp.spatial_top(reaction) @ contacts.frame[cid])[2]
    pos_fz = wp.max(0.0, vertical_force)
    role = sgeom.geom_role[other]
    if role == 0 or role == 1:
        wp.atomic_add(sreadings.head_bill_force, world, substep, pos_fz)
    elif role == 2:
        wp.atomic_add(sreadings.other_force, world, substep, pos_fz)


@wp.kernel
def _standup_after(
    sgeom: StandupGeometry,
    sreadings: StandupReadings,
    xipos: wp.array2d(dtype=wp.vec3),
    site_xpos: wp.array2d(dtype=wp.vec3),
    substep: int,
):
    world = wp.tid()
    sreadings.torso_xipos_z[world, substep] = xipos[world, sgeom.torso_body][2]
    hz = xipos[world, sgeom.head_body][2]
    bz = site_xpos[world, sgeom.beak_site][2]
    sreadings.head_z[world, substep] = wp.min(hz, bz)


class StandupSensors(FastSensors):
    """FastSensors extended with head+bill floor load, other non-foot load, torso xipos_z, and head_z."""

    extra_channels = ("head_bill_force", "other_force", "torso_xipos_z", "head_z")

    def __init__(self, model, spec, wmodel, data, driver, device, *, positive_fz_slip=False):
        super().__init__(model, spec, wmodel, data, driver, device, positive_fz_slip=positive_fz_slip)
        self.channels = FastSensors.channels + self.extra_channels
        self.sgeom = StandupGeometry()
        self.sreadings = StandupReadings()

        feet = [model.body(f"{s}_ankle_roll").id for s in ("left", "right")]
        roles = np.full(model.ngeom, 2, dtype=np.int32)
        for g in range(model.ngeom):
            label = model.geom(g).name or ""
            if "bill" in label or "beak" in label:
                roles[g] = 1
            elif "head" in label:
                roles[g] = 0
            elif int(model.geom_bodyid[g]) in feet:
                roles[g] = 3 + feet.index(int(model.geom_bodyid[g]))

        def upload(value, dtype):
            return wp.array(np.ascontiguousarray(value), dtype=dtype, device=self.device)

        self.sgeom.floor = int(self.geometry.floor)
        self.sgeom.geom_role = upload(roles, int)
        self.sgeom.torso_body = int(model.body("torso").id)
        self.sgeom.head_body = int(model.body("head_roll").id)
        self.sgeom.beak_site = int(model.site("beak_tip").id)

        for name in self.extra_channels:
            arr = wp.zeros((data.nworld, SUBSTEPS), dtype=float, device=self.device)
            setattr(self.sreadings, name, arr)
            setattr(self, name, wp.to_torch(arr))

    def before_step(self, substep):
        super().before_step(substep)
        wp.launch(
            _standup_before,
            self.data.nworld,
            [self.sreadings, substep],
            device=self.device,
            block_dim=64,
        )

    def after_step(self, substep):
        super().after_step(substep)
        d, m = self.data, self.wmodel
        wp.launch(
            _collect_standup_contacts,
            d.naconmax,
            [
                self.sgeom,
                self.sreadings,
                d.nworld,
                int(m.opt.cone),
                self.contacts,
                d.nacon,
                d.nefc,
                d.njmax,
                d.efc.force,
                substep,
            ],
            device=self.device,
            block_dim=128,
        )
        wp.launch(
            _standup_after,
            d.nworld,
            [self.sgeom, self.sreadings, d.xipos, d.site_xpos, substep],
            device=self.device,
            block_dim=64,
        )
