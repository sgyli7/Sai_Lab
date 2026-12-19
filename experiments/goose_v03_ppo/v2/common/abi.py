"""Unified V2 50 Hz observation/target ABI and ONNX export for Goose V0.3R3 280."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from ...direct_locomotion import resting_center
from ...plant import ARTIFACTS, PHYSICS_DT, POLICY_DT, write_json
from ...policy import (
    ActionMap,
    BEAK_AXIS,
    BEAK_COMMAND,
    BEAK_GATE,
    COMMAND_DIM,
    COMMAND_NAMES,
    FRAME_DIM,
    HISTORY,
    MODES,
    N_JOINTS,
    OBS_DIM,
    TRANSPORT_MODE,
    body_vector,
    observation,
    student_frame,
)
from ...qualification import UPPER, UPPER_AMPLITUDE

V2_ABI_VERSION = 2
CLOCK_DIM = 2
V2_OBS_DIM = OBS_DIM + CLOCK_DIM  # 266 = 4*60 proprio + 24 command + 2 clock
NON_CYCLIC_CLOCK = (0.0, 1.0)
_MAIN_ARTIFACTS_BASE = Path.home() / "Projects/Sai_Lab/Bevy_Sim2Sim/artifacts"


def shared_artifacts_root() -> Path:
    """Resolve the shared Goose V0.3R3 V2 artifact directory across worktrees and Colab."""
    override = os.environ.get("GOOSE_V2_ARTIFACTS_DIR")
    if override:
        return Path(override)
    local_v2 = ARTIFACTS / "goose_v03r3_ppo_v2_20261211"
    if local_v2.is_dir():
        return local_v2
    if _MAIN_ARTIFACTS_BASE.is_dir():
        return _MAIN_ARTIFACTS_BASE / "goose_v03r3_ppo_v2_20261211"
    return local_v2

BEAK_MIN_RAD = -0.65
BEAK_MAX_RAD = 0.0

PREVIOUS_TARGET_SLICE = slice(OBS_DIM - COMMAND_DIM - N_JOINTS, OBS_DIM - COMMAND_DIM)
COMMAND_SLICE = slice(OBS_DIM - COMMAND_DIM, OBS_DIM)
CLOCK_SLICE = slice(OBS_DIM, V2_OBS_DIM)

EXPECTED_ORDER = (
    "neck_yaw",
    "neck_pitch",
    "neck_mid_pitch",
    "head_pitch",
    "head_roll",
    "beak_input_rotor",
) + tuple(
    f"{side}_{joint}"
    for side in ("right", "left")
    for joint in (
        "hip_yaw",
        "hip_roll",
        "hip_pitch",
        "knee_pitch",
        "ankle_pitch",
        "ankle_roll",
    )
)


@dataclass(frozen=True)
class SkillScalePreset:
    """Per-skill action-scale preset around resting_center(spec, knee_bend)."""

    name: str
    upper: tuple[float, ...]
    leg: tuple[float, ...]
    default_knee_bend: float = 0.30

    def full_scale(self) -> tuple[float, ...]:
        if len(self.upper) != 6 or len(self.leg) != 6:
            raise ValueError("Preset requires 6 upper and 6 per-leg scales")
        return self.upper + self.leg + self.leg


# Upper scales strictly cover qualification.UPPER_AMPLITUDE=(0.20, 0.12, 0.10, 0.14, 0.10, 0.30)
# plus beak actuation over [-0.65, 0.0] when enabled.
_LOCOMOTION_UPPER = (0.24, 0.16, 0.14, 0.18, 0.14, 0.65)

SKILL_SCALE_PRESETS: dict[str, SkillScalePreset] = {
    "walk": SkillScalePreset(
        name="walk",
        upper=_LOCOMOTION_UPPER,
        leg=(0.32, 0.38, 0.65, 0.90, 0.48, 0.30),
        default_knee_bend=0.30,
    ),
    # With knee_bend=0.30 (hip center +-0.15, knee center +-0.30):
    # - hip_pitch scale 1.10 reaches [-1.25, +0.95] (full +-0.95 rad from neutral)
    # - knee_pitch scale 1.25 reaches 0.30 + 1.25 = 1.55 rad (~88.8 deg, inside 1.99 rad limit)
    "run": SkillScalePreset(
        name="run",
        upper=_LOCOMOTION_UPPER,
        leg=(0.32, 0.38, 1.10, 1.25, 0.55, 0.30),
        default_knee_bend=0.30,
    ),
    "squat": SkillScalePreset(
        name="squat",
        upper=(0.30, 0.25, 0.20, 0.30, 0.20, 0.65),
        leg=(0.35, 0.38, 1.05, 1.75, 0.75, 0.35),
        default_knee_bend=0.30,
    ),
    "standup": SkillScalePreset(
        name="standup",
        upper=(0.45, 0.85, 0.35, 1.00, 0.40, 0.65),
        leg=(0.50, 0.44, 2.20, 1.85, 0.85, 0.42),
        default_knee_bend=0.0,
    ),
    "pickup": SkillScalePreset(
        name="pickup",
        upper=(0.45, 0.85, 0.35, 1.60, 0.40, 0.65),
        leg=(0.45, 0.44, 1.25, 1.99, 0.75, 0.40),
        default_knee_bend=0.30,
    ),
}
_PRESET_ALIASES = {
    "default": "walk",
    "stand": "walk",
    "recover": "standup",
    "transport": "pickup",
}


def resolve_skill_preset(skill: str) -> SkillScalePreset:
    canonical = _PRESET_ALIASES.get(skill, skill)
    if canonical not in SKILL_SCALE_PRESETS:
        known = sorted((*SKILL_SCALE_PRESETS, *_PRESET_ALIASES))
        raise ValueError(f"Unknown V2 skill preset {skill!r}; expected one of {known}")
    return SKILL_SCALE_PRESETS[canonical]


def make_v2_observation(
    history: Tensor,
    command: Tensor,
    clock: Tensor | None = None,
) -> Tensor:
    """Assemble [..., 266] float32 observation from 4x60 history, 24 command, and 2D clock."""
    base = observation(history, command)
    if clock is None:
        default = base.new_tensor(NON_CYCLIC_CLOCK)
        clock_tensor = default.expand(*base.shape[:-1], CLOCK_DIM)
    else:
        clock_tensor = torch.as_tensor(clock, dtype=base.dtype, device=base.device)
        if clock_tensor.shape != (*base.shape[:-1], CLOCK_DIM):
            raise ValueError(
                f"Expected clock shape {(*base.shape[:-1], CLOCK_DIM)}, got {tuple(clock_tensor.shape)}"
            )
    return torch.cat((base, clock_tensor), dim=-1)


class UnifiedTargets(nn.Module):
    """Unified V2 action map from raw [-1, 1] actor outputs and 266-D obs to 18 absolute rad targets.

    Fixes DirectTargets limits:
    1) Upper-body scales cover full qualification UPPER_AMPLITUDE=(0.20, 0.12, 0.10, 0.14, 0.10, 0.30)
       and allow beak actuation in [-0.65, 0.0] whenever command[beak] != 0 or command[transport] > 0.5,
       while returning strictly 0.0 rad otherwise.
    2) Per-skill leg scale presets unlock run hip_pitch +-0.95 rad and knee_pitch up to 1.55 rad
       (vs old 0.92 rad / 52.7 deg lock), as well as wide ranges for standup and pickup.
    """

    def __init__(
        self,
        spec,
        *,
        skill: str = "walk",
        action_gain: float = 0.55,
        knee_bend: float | None = None,
        scale: Sequence[float] | None = None,
        beak_range: tuple[float, float] = (BEAK_MIN_RAD, BEAK_MAX_RAD),
    ) -> None:
        super().__init__()
        if tuple(spec.names) != EXPECTED_ORDER or float(spec.neutral[BEAK_AXIS]) != 0.0:
            raise ValueError("UnifiedTargets requires the official 18-joint quiet-beak order")
        if not 0.0 < float(action_gain) <= 1.0:
            raise ValueError("action_gain must be in (0, 1]")

        preset = resolve_skill_preset(skill)
        bend = preset.default_knee_bend if knee_bend is None else float(knee_bend)
        scale_values = preset.full_scale() if scale is None else tuple(float(v) for v in scale)
        if len(scale_values) != N_JOINTS or any(not np.isfinite(v) or v <= 0.0 for v in scale_values):
            raise ValueError("Expected 18 positive finite joint target scales")

        lower, upper = torch.tensor(spec.command_ranges, dtype=torch.float32).T
        neutral = torch.tensor(spec.neutral, dtype=torch.float32)
        beak_lo = max(float(lower[BEAK_AXIS]), float(beak_range[0]))
        beak_hi = min(float(upper[BEAK_AXIS]), float(beak_range[1]))
        if not (beak_lo < 0.0 and beak_lo <= beak_hi <= 0.0):
            raise ValueError(f"Invalid active beak range [{beak_lo}, {beak_hi}]")

        self.skill = skill
        self.preset_name = preset.name
        self.knee_bend = bend
        self.action_gain = float(action_gain)
        self.beak_min = beak_lo
        self.beak_max = beak_hi
        self.position = ActionMap(lower, neutral, upper, stable_stance=True)

        self.register_buffer("neutral", neutral)
        self.register_buffer("center", torch.tensor(resting_center(spec, bend), dtype=torch.float32))
        self.register_buffer("lower", lower)
        self.register_buffer("upper", upper)
        self.register_buffer("scale", torch.tensor(scale_values, dtype=torch.float32))

    def forward(self, raw: Tensor, obs: Tensor) -> Tensor:
        if not torch.jit.is_tracing() and obs.shape[-1] not in (OBS_DIM, V2_OBS_DIM):
            raise ValueError(f"Expected {V2_OBS_DIM}-D (or {OBS_DIM}-D) obs, got {obs.shape[-1]}")
        action = raw.clamp(-1.0, 1.0)
        desired = (self.center + self.scale * action).maximum(self.lower).minimum(self.upper)
        previous = self.position(obs[..., PREVIOUS_TARGET_SLICE])
        targets = previous + self.action_gain * (desired - previous)

        command = obs[..., COMMAND_SLICE]
        enabled = (command[..., BEAK_COMMAND] != 0.0) | (command[..., TRANSPORT_MODE] > 0.5)
        wished_beak = (self.scale[BEAK_AXIS] * action[..., BEAK_AXIS]).clamp(self.beak_min, self.beak_max)
        beak_step = (previous[..., BEAK_AXIS] + self.action_gain * (wished_beak - previous[..., BEAK_AXIS])).clamp(
            self.beak_min, self.beak_max
        )
        beak = torch.where(enabled, beak_step, torch.zeros_like(beak_step))
        targets = torch.cat((targets[..., :BEAK_AXIS], beak[..., None], targets[..., BEAK_AXIS + 1 :]), dim=-1)
        return targets.maximum(self.lower).minimum(self.upper)

    def from_observation(self, raw: Tensor, obs: Tensor) -> Tensor:
        return self.forward(raw, obs)

    def contract_dict(self) -> dict:
        return {
            "abi_version": V2_ABI_VERSION,
            "observation_count": V2_OBS_DIM,
            "base_observation_count": OBS_DIM,
            "clock_dim": CLOCK_DIM,
            "action_count": N_JOINTS,
            "joint_order": list(EXPECTED_ORDER),
            "command_order": list(COMMAND_NAMES),
            "mode_order": list(MODES),
            "absolute_radians": True,
            "beak_gate": "beak!=0 or transport>0.5 else 0.0",
            "beak_active_range_rad": [self.beak_min, self.beak_max],
            "preset": self.preset_name,
            "skill": self.skill,
            "knee_bend_rad": self.knee_bend,
            "action_gain": self.action_gain,
            "neutral_rad": self.neutral.detach().cpu().tolist(),
            "center_rad": self.center.detach().cpu().tolist(),
            "scale_rad": self.scale.detach().cpu().tolist(),
            "lower_rad": self.lower.detach().cpu().tolist(),
            "upper_rad": self.upper.detach().cpu().tolist(),
            "upper_amplitude_ref_rad": dict(zip(UPPER, UPPER_AMPLITUDE, strict=True)),
        }


class _StatelessRNNWrapper(nn.Module):
    """Stateless batch-safe wrapper for exporting rsl_rl RNNModel with dynamic batch."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.rnn = copy.deepcopy(model.rnn.rnn)
        self.mlp = copy.deepcopy(model.mlp)
        if getattr(model, "distribution", None) is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.obs_normalizer(x)
        x, _ = self.rnn(x.unsqueeze(0))
        out = self.mlp(x.squeeze(0))
        return self.deterministic_output(out)


class AbsoluteV2TargetActor(nn.Module):
    """Exportable 266-D -> 18-D absolute radian actor combining policy mean and UnifiedTargets."""

    def __init__(self, actor: nn.Module, actions: UnifiedTargets) -> None:
        super().__init__()
        if getattr(actor, "is_recurrent", False):
            self.actor = _StatelessRNNWrapper(actor)
        elif hasattr(actor, "as_jit"):
            self.actor = actor.as_jit()
        else:
            self.actor = copy.deepcopy(actor)
        self.actions = copy.deepcopy(actions)

    def forward(self, obs: Tensor) -> Tensor:
        raw = self.actor(obs)
        return self.actions(raw, obs)


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tile_batch(sample: Tensor, target_batch: int) -> Tensor:
    repeats = (target_batch + sample.shape[0] - 1) // sample.shape[0]
    return sample.repeat(repeats, 1)[:target_batch]


def export_v2_onnx(
    actor: nn.Module,
    action_map: UnifiedTargets,
    destination: Path | str,
    observations: Tensor,
    *,
    skill: str | None = None,
    phase_hz: float = 0.0,
    metadata: Mapping | None = None,
    receipt_path: Path | str | None = None,
    checkpoint_path: Path | str | None = None,
    checkpoint_update: int | None = None,
    atol: float = 2e-5,
) -> dict:
    """Export V2 actor to ONNX, verify ORT parity across batch 1/8/96 + quiet beak, write policy.json."""
    import onnx
    import onnxruntime as ort

    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = Path(receipt_path) if receipt_path is not None else dest.with_name("policy.json")

    sample = observations.detach().cpu().to(torch.float32)
    if sample.ndim != 2 or sample.shape[-1] != V2_OBS_DIM or sample.shape[0] < 1:
        raise ValueError(f"Expected 2-D observations with width {V2_OBS_DIM}, got {tuple(sample.shape)}")

    module = AbsoluteV2TargetActor(actor, action_map).cpu().eval()
    export_sample = _tile_batch(sample, 8)
    lower_np = action_map.lower.detach().cpu().numpy()
    upper_np = action_map.upper.detach().cpu().numpy()

    with NamedTemporaryFile(dir=dest.parent, suffix=".onnx", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    parity_by_batch: dict[str, float] = {}
    overall_error = 0.0
    try:
        with torch.no_grad():
            torch.onnx.export(
                module,
                export_sample,
                str(tmp_path),
                input_names=["obs"],
                output_names=["targets"],
                dynamic_axes={"obs": {0: "batch"}, "targets": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
            onnx.checker.check_model(str(tmp_path))

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(str(tmp_path), sess_options=opts, providers=["CPUExecutionProvider"])
            in_meta = session.get_inputs()
            out_meta = session.get_outputs()
            if (
                len(in_meta) != 1
                or len(out_meta) != 1
                or in_meta[0].name != "obs"
                or out_meta[0].name != "targets"
                or in_meta[0].shape[-1] != V2_OBS_DIM
                or out_meta[0].shape[-1] != N_JOINTS
            ):
                raise RuntimeError("Exported V2 ONNX tensor interface mismatch")

            # Verify ORT parity across batch=1, 8, 96
            for batch_size in (1, 8, 96):
                batch_obs = _tile_batch(sample, batch_size)
                expected = module(batch_obs).numpy()
                actual = session.run(["targets"], {"obs": batch_obs.numpy()})[0]
                if actual.shape != (batch_size, N_JOINTS) or not np.isfinite(actual).all():
                    raise RuntimeError(f"Nonfinite or malformed ORT output for batch={batch_size}")
                if np.any(actual < lower_np - 1e-6) or np.any(actual > upper_np + 1e-6):
                    raise RuntimeError(f"ORT output violated command limits for batch={batch_size}")
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=atol)
                diff = float(np.max(np.abs(actual - expected)))
                parity_by_batch[f"batch_{batch_size}"] = diff
                overall_error = max(overall_error, diff)

            # Strict quiet-beak + active-beak/transport verification
            beak_probe = _tile_batch(sample, 4).clone()
            beak_probe[:, PREVIOUS_TARGET_SLICE] = -0.5  # prior open beak must still close strictly on quiet
            beak_probe[:, COMMAND_SLICE] = 0.0
            # Row 0: stand quiet (beak=0, transport=0)
            beak_probe[0, OBS_DIM - COMMAND_DIM + MODES.index("stand")] = 1.0
            # Row 1: velocity quiet (beak=0, transport=0)
            beak_probe[1, OBS_DIM - COMMAND_DIM + MODES.index("velocity")] = 1.0
            # Row 2: explicit beak command
            beak_probe[2, OBS_DIM - COMMAND_DIM + MODES.index("stand")] = 1.0
            beak_probe[2, OBS_DIM - COMMAND_DIM + BEAK_COMMAND] = -0.35
            # Row 3: transport mode active (command[transport] > 0.5)
            beak_probe[3, OBS_DIM - COMMAND_DIM + TRANSPORT_MODE] = 1.0

            expected_probe = module(beak_probe).numpy()
            actual_probe = session.run(["targets"], {"obs": beak_probe.numpy()})[0]
            np.testing.assert_allclose(actual_probe, expected_probe, rtol=1e-4, atol=atol)
            overall_error = max(overall_error, float(np.max(np.abs(actual_probe - expected_probe))))

            if np.any(actual_probe[:2, BEAK_AXIS] != 0.0):
                raise RuntimeError(
                    f"Quiet-beak violation in exported V2 ONNX: {actual_probe[:2, BEAK_AXIS].tolist()}"
                )
            for idx in (2, 3):
                val = float(actual_probe[idx, BEAK_AXIS])
                if not (action_map.beak_min - 1e-6 <= val <= action_map.beak_max + 1e-6):
                    raise RuntimeError(f"Active beak target out of [-0.65, 0.0]: {val}")

        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)

    actor_sha = _file_sha256(dest)
    resolved_skill = skill or action_map.skill
    payload = {
        "schema": "goose-v03r3-v2-policy-v1",
        "abi_version": V2_ABI_VERSION,
        "skill": resolved_skill,
        "actor": dest.name,
        "actor_sha256": actor_sha,
        "actor_period_s": POLICY_DT,
        "physical_period_s": PHYSICS_DT,
        "phase_hz": float(phase_hz),
        "clock_mode": "cyclic" if float(phase_hz) > 0.0 else "fixed_non_cyclic",
        "non_cyclic_clock": list(NON_CYCLIC_CLOCK),
        "input": {
            "name": "obs",
            "shape": ["batch", V2_OBS_DIM],
            "dtype": "float32",
            "layout": [
                f"{HISTORY}x{FRAME_DIM}_proprio_oldest_first",
                f"{COMMAND_DIM}_unified_command",
                "2_clock_sin_cos",
            ],
        },
        "output": {
            "name": "targets",
            "shape": ["batch", N_JOINTS],
            "dtype": "float32",
            "unit": "absolute radians",
        },
        "actor_contract": action_map.contract_dict(),
        "ort_parity_max_abs_rad": {**parity_by_batch, "overall": overall_error},
        "quiet_beak_verified": True,
        "recurrent": bool(getattr(actor, "is_recurrent", False)),
    }
    if checkpoint_path is not None:
        cp = Path(checkpoint_path)
        payload["checkpoint"] = cp.name
        if cp.is_file():
            payload["checkpoint_sha256"] = _file_sha256(cp)
    if checkpoint_update is not None:
        payload["checkpoint_update"] = int(checkpoint_update)
    if metadata:
        payload["metadata"] = json.loads(json.dumps(dict(metadata), allow_nan=False))

    write_json(receipt, payload)
    return payload
