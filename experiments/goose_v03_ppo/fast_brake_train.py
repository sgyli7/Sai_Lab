"""Bounded R3 brake PPO. Reuses fast_train without changing the velocity trainer."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from pathlib import Path
import signal

import numpy as np
import torch

from . import fast_train
from .fast_brake_task import (
    AGE_MAX_S, AGE_TAIL, ArchivedStarts, SOURCES, STOP_TICKS, apply_archive_rows,
    braking_terms, row_source_layout, stop_age_features,
)
from .learn import atomic_save
from .plant import NativeWorld, OUTPUT, digest, source_identity, write_json
from .policy import N_JOINTS, OBS_DIM

ROOT = OUTPUT / "fast_gpu_20261203"
ARCHIVES = (("walk", 100), ("walk", 250), ("run", 100), ("run", 250), ("run", 325))
PARENT = ROOT / "walk/update_00250.pt"
WALK_CONTROL = ROOT / "walk/policy_00300.json"
DESIGN = {
    "stage": "r3_fast_brake_v1",
    "control_mode": "stop; original stand command vector",
    "actor_tail": AGE_TAIL,
    "stop_age_max_s": AGE_MAX_S,
    "episode_control_ticks": STOP_TICKS,
    "starts": {source: fraction for source, fraction in zip(SOURCES, (.25, .25, .125, .125, .125, .125), strict=True)},
    "architecture": "one PPO actor, no force, handoff slate, nominal phase or COM input in actor",
    "hold_gate": "speed_at_1s <= .04 m/s, max drift from 1s anchor <= .05 m, terminal 25 quiet bilateral ticks",
    "reward_oracle": "20ms solved COM and contact/drive terms only in reward and critic",
}


def verified_checkpoint(root, skill, update):
    path = root / skill / f"policy_{update:05d}.json"
    publication = fast_train.read_publication(path)
    if not publication:
        raise ValueError(f"Missing or corrupt immutable publication {path}")
    meta, checkpoint_path = publication
    if meta["skill"] != skill or meta["checkpoint_update"] != update:
        raise ValueError(f"Archive stage or update mismatch {path}")
    return meta, checkpoint_path


def archive_items(root):
    native = {mass: source_identity(mass) for mass in ("light", "heavy")}
    for skill, update in ARCHIVES:
        publication, path = verified_checkpoint(root, skill, update)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        ident = saved["identity"]
        if (ident["native_source"] != native or ident["skill"] != skill or ident["world_layout"] != "mixed"
                or ident["actor_contract"] != publication["actor_contract"] or saved["update"] != update):
            raise ValueError(f"Archive state and publication are incompatible: {path}")
        if digest(path) != publication["checkpoint_sha256"]:
            raise ValueError(f"Archive changed during loading: {path}")
        yield {
            "skill": skill, "update": update, "checkpoint": str(path),
            "checkpoint_sha256": publication["checkpoint_sha256"],
            "actor_sha256": publication["actor_sha256"],
        }, saved


class BrakeMirror:
    """The original reflection is correct for proprioception and motor outputs; STOP age is even."""

    def __init__(self, original):
        self.original = original

    def __call__(self, env, obs=None, actions=None):
        mirrored_obs, mirrored_actions = self.original(env, obs=obs, actions=actions)
        if obs is not None:
            mirrored_obs["actor"][obs.batch_size[0]:, OBS_DIM:] = obs["actor"][:, OBS_DIM:]
        return mirrored_obs, mirrored_actions


def publish_brake(output, checkpoint, task, ppo, *, recovery=None):
    """Use durable native checkpoints, but publish only the actual brake ABI."""
    update, ident = checkpoint["update"], checkpoint["identity"]
    suffix = f"{update:05d}"
    prefix = "recovery" if recovery else "policy"
    receipt = output / f"{prefix}_{suffix}.json"
    checkpoint_path = output / f"{'recovery' if recovery else 'update'}_{suffix}.pt"
    if receipt.is_file() and fast_train.read_publication(receipt):
        raise FileExistsError(f"Brake publication already committed at {receipt}")
    row = checkpoint["row"]
    public = {
        **ident, "initial_actor": checkpoint["initial_actor"], "checkpoint_update": update,
        "training_control_steps": update*ident["transitions_per_update"], "checkpoint": checkpoint_path.name,
        "scope": "learner recovery" if recovery else "brake training candidate",
        "course_progress": row["course_progress"], "last_update_training_metrics": row["task_metrics"],
    }
    if recovery:
        public["recovery_reason"] = recovery
    else:
        actor = output / f"actor_{suffix}.onnx"
        with torch.random.fork_rng(devices=[task.dev.index] if task.dev.type == "cuda" else []):
            parity = fast_train.walk.export(task, ppo, actor)
        fast_train.fsync(actor)
        public.update(
            actor=actor.name, actor_sha256=digest(actor), parity_rad=parity,
            input={"name": "obs", "size": OBS_DIM+2, "dtype": "float32", "tail": AGE_TAIL},
            output={"name": "targets", "shape": [N_JOINTS], "unit": "absolute radians"},
            deployment_clock={"age_origin": "first control receiving STOP", "period_s": .02,
                              "age_max_s": AGE_MAX_S, "nominal_phase_required": False},
        )
    atomic_save(checkpoint, checkpoint_path)
    fast_train.fsync_directory(output)
    write_json(receipt, {**public, "checkpoint_sha256": digest(checkpoint_path)})
    fast_train.fsync_directory(output)
    print(f"EVENT brake_publication {update} {receipt}", flush=True)
    return checkpoint_path


@contextmanager
def isolated_brake_hooks():
    # Only this process uses these scoped hooks. Velocity files/publications and the
    # common trainer's state/optimizer/entropy/clipping/resume path stay untouched.
    old_identity, old_build, old_publish = fast_train.identity_for, fast_train.walk.build, fast_train.publish

    def brake_identity(args, task):
        identity = old_identity(args, task)
        identity["skill"] = "brake"
        identity["phase_frequency_hz"] = None
        identity["braking"] = DESIGN
        identity["archive_bank"] = task.bank.summary()
        identity["code_sha256"][Path(__file__).name] = digest(Path(__file__))
        if WALK_CONTROL.is_file():
            comparison, saved = verified_checkpoint(ROOT, "walk", 300)
            identity["equal_budget_walk_control"] = {
                "starting_update": 250, "ending_update": 300, "additional_control_steps": 50*identity["transitions_per_update"],
                "actor_sha256": comparison["actor_sha256"], "checkpoint_sha256": comparison["checkpoint_sha256"],
                "checkpoint": str(saved),
            }
        return fast_train.json_values(identity)

    def brake_build(task, args, horizon):
        ppo = old_build(task, args, horizon)
        ppo.symmetry.data_augmentation_func = BrakeMirror(ppo.symmetry.data_augmentation_func)
        return ppo

    fast_train.identity_for, fast_train.walk.build, fast_train.publish = brake_identity, brake_build, publish_brake
    try:
        yield
    finally:
        fast_train.identity_for, fast_train.walk.build, fast_train.publish = old_identity, old_build, old_publish


def task_factory(args):
    from .fast_brake_task import FastBrakeTask
    from .fast_world import FastWorld

    world = FastWorld(args.worlds, device="cuda:0", grouped=False, nconmax=args.nconmax, njmax=args.njmax)
    try:
        bank = ArchivedStarts(archive_items(ROOT), world.spec)
        return FastBrakeTask(world, bank, seed=args.seed)
    except BaseException:
        world.close()
        raise



def audit_bank(output):
    """Check real archive contents, masked copying, reward behavior and export on CPU."""
    from tempfile import TemporaryDirectory
    from .direct_locomotion import DirectTargets
    from .phase_squat_cycle import STAND_COMMAND
    from .v02_velocity_baseline import PhaseTargets
    from tensordict import TensorDict

    torch.set_num_threads(1)
    native = NativeWorld("light")
    bank = ArchivedStarts(archive_items(ROOT), native.spec)
    moving_receipt = bank.summary()
    dims = 32
    layout = row_source_layout(dims).reshape(4, -1)
    assert (layout[:,:4] < 2).all() and (layout[:,4:].sort().values == torch.arange(2,6)).all()
    sample = []
    mask_checks = 0
    for pool in bank.pools.values():
        source_rows = bank.draw(pool, 2, torch.Generator().manual_seed(19))
        index = torch.tensor([1, 3])
        def blank(mapping):
            return {k: torch.full((5, *value.shape[1:]), True if value.dtype == torch.bool else 7, dtype=value.dtype)
                    for k, value in mapping.items()}
        integration = blank(pool.state["integration"])
        driver = blank(pool.state["driver"])
        boundary = blank(pool.state["boundary"])
        sensors = blank(pool.state["sensors"])
        rows = blank(pool.state["rows"])
        def driver_restore(selected, destination):
            for key, value in selected.items():
                driver[key][destination] = value
        group = SimpleNamespace(integration=integration, boundary=boundary, default_hot=rows["hot"],
                                counters=rows["overflow"], push_invalid=rows["push_invalid"], stream=nullcontext,
                                driver=SimpleNamespace(restore=driver_restore),
                                sensors=SimpleNamespace(channels=tuple(sensors), **sensors))
        apply_archive_rows(group, index, pool, source_rows)
        for kind, destination_fields in (("integration", integration), ("driver", driver), ("boundary", boundary),
                                         ("sensors", sensors), ("rows", rows)):
            reference = blank(pool.state[kind])
            for field, value in destination_fields.items():
                reference[field][index] = pool.state[kind][field][source_rows]
                torch.testing.assert_close(value, reference[field], rtol=0, atol=0)
                mask_checks += 1
        sample.append(pool.state["actor"]["history"][source_rows].reshape(2, -1))
    frames = torch.cat(sample)
    command = torch.from_numpy(STAND_COMMAND).expand(dims, -1)
    ages = stop_age_features(torch.arange(dims) * 8)
    obs = torch.cat((frames, command, ages), dim=1)
    positions = DirectTargets(native.spec, action_gain=.55, knee_bend=.30)
    synthetic = TensorDict({"actor": obs, "privileged": torch.zeros(dims, 4)}, batch_size=[dims])
    world = SimpleNamespace(spec=native.spec, num_envs=dims)
    task = SimpleNamespace(world=world, dev=torch.device("cpu"), direct_action=positions,
                           action_model=PhaseTargets(positions), observe=lambda: synthetic)
    args = SimpleNamespace(sigma=.135, sigma_min=.07, sigma_max=.35, lr=7.5e-5)
    pp = fast_train.walk.build(task, args, 2)
    parent, source = verified_checkpoint(ROOT, "walk", 250)
    saved = torch.load(source, map_location="cpu", weights_only=False)
    pp.load(saved["ppo"], {"actor": True}, strict=True)
    for key, value in saved["ppo"]["actor_state_dict"].items():
        torch.testing.assert_close(pp.actor.state_dict()[key], value, rtol=0, atol=0)
    mirror = BrakeMirror(pp.symmetry.data_augmentation_func)
    reflected, _ = mirror(task, obs=synthetic)
    torch.testing.assert_close(reflected["actor"][dims:, OBS_DIM:], obs[:, OBS_DIM:], rtol=0, atol=0)
    speed = torch.tensor([.80, .40, .20, 0.])
    zeros, both = torch.zeros(4), torch.ones(4, dtype=torch.bool)
    dense, _ = braking_terms(speed, speed, zeros, zeros, torch.full((4,), STOP_TICKS), both, zeros)
    assert (dense[1:] > dense[:-1]).all()
    drifted, _ = braking_terms(speed, speed, zeros, torch.full((4,), .1), torch.full((4,), STOP_TICKS), both, zeros)
    assert (drifted < dense).all()
    with TemporaryDirectory() as temp:
        artifact = Path(temp)/"brake_parent_cpu_preflight.onnx"
        parity = fast_train.walk.export(task, pp, artifact)
        from .qualification import onnx_session
        ort = onnx_session(artifact, digest(artifact))
        output_targets, = ort.run(["targets"], {"obs": obs.numpy()})
        lo, hi = native.spec.command_ranges.T
        assert output_targets.shape == (dims,18) and np.isfinite(output_targets).all()
        assert np.all(output_targets >= lo-1.e-7) and np.all(output_targets <= hi+1.e-7)
        assert np.all(output_targets[:,5] == 0.)
    comparison, _ = verified_checkpoint(ROOT, "walk", 300)
    write_json(output, {"design": DESIGN, "parent_sha256": parent["checkpoint_sha256"],
                        "parent_exact_actor_and_normalizer_loaded": True, "archive_bank": moving_receipt,
                        "same_budget_walk_control_sha256": comparison["actor_sha256"],
                        "matching_archive_groups": len(bank.pools), "exact_masked_tensor_write_checks": mask_checks,
                        "cpu_export_parity_rad": parity, "scope": "real archive verification and synthetic CPU copy/export test",
                        "ppo_control_steps": 0, "physics_integrations": 0, "cuda_restore_validation": "pending"})
    print(f"EVENT brake_bank_cpu_audit_pass {output}", flush=True)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-bank", type=Path, help="CPU archive/data/ONNX preflight and receipt, no training")
    parser.add_argument("--output", type=Path, default=ROOT/"brake")
    parser.add_argument("--updates", default=50, type=int)
    parser.add_argument("--resume", nargs="?", const="auto")
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--kl-target", type=float)
    parser.add_argument("--leg-std-rad", type=float)
    parser.add_argument("--schedule-updates", default=50, type=int)
    args = parser.parse_args(argv)
    if args.audit_bank is not None:
        audit_bank(args.audit_bank)
        return
    if args.output.resolve() in ((ROOT/name).resolve() for name in ("walk", "run")):
        raise ValueError("The brake learner needs an independent output directory")
    if args.updates < 1 or args.schedule_updates < 2:
        raise ValueError("Invalid brake update budget")
    parent, path = verified_checkpoint(ROOT, "walk", 250)
    if path != PARENT.resolve() or parent["transitions_per_update"] != 4096*24:
        raise ValueError("Unexpected issued walking q250 initialization")
    args.skill = "walk"
    args.worlds, args.horizon, args.grouped = 4096, 24, False
    args.nconmax, args.njmax = 64, 320
    args.matmul_precision = None
    args.init_checkpoint = PARENT
    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    for trigger in (signal.SIGTERM, signal.SIGINT):
        signal.signal(trigger, request_stop)
    with isolated_brake_hooks():
        fast_train.train(args, task_factory, lambda: stopped)


if __name__ == "__main__":
    main()
