"""Weighted actor-only initialization from physically recorded momentum actions."""

import numpy as np
import torch
from tensordict import TensorDict

from .gait_rhythm import ACTOR_DIM, CMD
from .plant import POLICY_DT, digest
from .policy import COMMAND_DIM, N_JOINTS, OBS_DIM

EPOCHS = 80
BATCH = 256
LR = 3e-4
PREVIOUS = slice(OBS_DIM - COMMAND_DIM - N_JOINTS, OBS_DIM - COMMAND_DIM)


class GaitCorpus:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as data:
            obs, delta, limits, weights = (data[key] for key in (
                "observations", "target_delta_rad", "per_axis_limit_rad", "weight"))
        count = len(obs)
        if (count < 2 or obs.shape != (count, ACTOR_DIM) or delta.shape != (count, N_JOINTS)
            or limits.shape != (N_JOINTS,) or weights.shape != (count,)
            or not all(np.isfinite(values).all() for values in (obs, delta, limits, weights))):
            raise ValueError("Unexpected or nonfinite physical gait corpus")
        if (np.any(delta[:, 5] != 0.) or np.any(obs[:, PREVIOUS][:, 5] != 0.)
            or np.any(np.abs(obs[:, PREVIOUS]) > 1. + 1e-6)
            or np.any(limits < 0.) or np.any(weights < 0.) or not np.any(weights > 0.)
            or np.any(np.abs(delta) > limits[None, :] + 2e-7)):
            raise ValueError("Physical gait labels violate the pinned slew, weight or quiet-A5 contract")
        self.obs, self.delta, self.limits, self.weights = (
            torch.as_tensor(array, dtype=torch.float32, device=device) for array in (obs, delta, limits, weights)
        )
        self.identity = {
            "sha256": digest(path), "rows": count, "actor_dim": ACTOR_DIM,
            "per_axis_limit_rad": limits.tolist(), "epochs": EPOCHS, "batch_size": BATCH, "lr": LR,
        }


def clone_actor(actor, actions, corpus, seed):
    actor.obs_normalizer.eval()
    optimizer = torch.optim.Adam(actor.parameters(), lr=LR)
    generator = torch.Generator(device=corpus.obs.device).manual_seed(seed)
    # Use the demonstrated signed deltas; the absolute map still applies ROM,
    # and diagnostics score executed radian positions after that projection.
    y = (corpus.delta / corpus.limits.clamp_min(1e-8)).clamp(-1., 1.)
    axes = corpus.limits > 0.
    axes[5] = False
    if not bool(axes.any()):
        raise ValueError("Expected nonzero slew limits for at least one learnable axis")

    def forward(obs):
        return actor(TensorDict({"actor": obs}, batch_size=[len(obs)]))

    for _ in range(EPOCHS):
        order = torch.randperm(len(y), device=y.device, generator=generator)
        for batch in order.split(BATCH):
            prediction = forward(corpus.obs[batch])
            error = (prediction[:, axes] - y[batch][:, axes]).square().mean(1)
            weights = corpus.weights[batch]
            loss = (error * weights).sum() / weights.sum().clamp_min(1e-12)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        accumulated = torch.zeros(N_JOINTS, device=y.device)
        for ids in torch.arange(len(y), device=y.device).split(BATCH):
            obs = corpus.obs[ids]
            prior = actions.absolute(obs[:, PREVIOUS])
            actual_delta = actions(forward(obs), obs) - prior
            accumulated += ((actual_delta - corpus.delta[ids]).square() * corpus.weights[ids, None]).sum(0)
        mean = accumulated / corpus.weights.sum()
        rms = mean.sqrt()
        if not bool(rms.isfinite().all()):
            raise RuntimeError("Actor cloning produced a nonfinite physical fit")
    return {"weighted_delta_rms_rad": float(mean[axes].mean().sqrt()),
            "weighted_delta_rms_per_axis_rad": rms.tolist(),
            "normalizer_count": int(actor.obs_normalizer.count), **corpus.identity}


@torch.no_grad()
def diagnostic_rollout(task, actor, steps=100):
    """Separate initial native neutral and moving rows without retaining changes."""
    state = task.snapshot()
    started_moving = task.seeded.clone()
    origin = task.world.torso_com[:, :2].clone()
    heading = task.start_heading.clone()
    alive = torch.ones_like(started_moving)
    valid_forward = torch.zeros(len(alive), device=task.dev)
    contacts = 0
    active_samples = torch.zeros_like(started_moving, dtype=torch.long)
    try:
        obs = task.observe()
        for _ in range(steps):
            active_samples += alive & (task.command[:, CMD["velocity"]] > .5)
            obs, _, done, _ = task.step(actor(obs))
            contacts += int((task.recent_credit & alive).sum())
            alive &= ~done
            displacement = ((task.world.torso_com[:, :2] - origin) * heading).sum(1)
            valid_forward = torch.where(alive, displacement, valid_forward)
        return {
            "duration_s": steps * POLICY_DT, "aggregate_credited_contacts": contacts,
            **{label: {"starts": int(mask.sum()), "survived": int((alive & mask).sum()),
                       "active_control_samples_before_failure_or_end": int(active_samples[mask].sum()),
                       "forward_displacement_before_failure_or_end_m": valid_forward[mask].tolist()}
               for label, mask in (("neutral", ~started_moving), ("moving", started_moving))},
        }
    finally:
        task.restore(state)
