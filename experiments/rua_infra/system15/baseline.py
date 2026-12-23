"""Base interface and RuleSafetyBaseline lower bound for System 1.5."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import time

import numpy as np

from ..core.bus import ObservationFrame
from ..core.protocol import DerateLevel, System15Decision


class System15Backend(ABC):
    """Single-forward non-autoregressive tactical decision gate (0 output tokens)."""

    name: str = "base"

    @abstractmethod
    def predict_single_forward(self, frame: ObservationFrame) -> System15Decision:
        """Evaluate synchronized cameras + telemetry in one deterministic forward pass."""


class RuleSafetyBaseline(System15Backend):
    """Pure state/force heuristic lower bound (<0.2 ms) for System 1.5 benchmarking.

    Does not inspect RGB cameras; therefore it cannot anticipate distant visual
    roadblocks or shifted boxes until physical terrain ray/contact thresholds trigger.
    """

    name: str = "RuleSafetyBaseline"

    def predict_single_forward(self, frame: ObservationFrame) -> System15Decision:
        t0 = time.perf_counter()
        snap = frame.snapshot
        side = frame.sideband
        ts = snap.terrain_summary

        max_step = float(ts.get("ahead_max_step_m", 0.0))
        min_drop = float(ts.get("ahead_min_drop_m", 0.0))
        slope_deg = float(ts.get("slope_deg", 0.0))

        cancel_prob = 0.05
        derate = DerateLevel.NORMAL
        rec_skill = snap.active_skill
        ood_score = 0.05
        ood_abstain = False
        reason = "nominal"

        # 1. Physical instability
        if not snap.all_safe or snap.up_z < 0.78:
            cancel_prob = 0.98
            derate = DerateLevel.HOLD
            rec_skill = "safe_park"
            ood_score = 0.95
            ood_abstain = True
            reason = f"attitude_unsafe(up_z={snap.up_z:.2f})"
        # 2. Cargo unsecured during transport
        elif snap.active_skill in ("loaded_crawl", "flat_drive", "stairs_40") and side is not None:
            if side.manip_phase in ("SECURED", "CLAMPING") and not side.cargo_secured:
                cancel_prob = 0.96
                derate = DerateLevel.HOLD
                rec_skill = "safe_park"
                ood_score = 0.90
                ood_abstain = True
                reason = "cargo_unsecured"
        # 3. Roadblock or 60 mm+ terrain anomaly detected by corridor raycast
        if not ood_abstain:
            if max_step >= 0.10:
                cancel_prob = 0.95
                derate = DerateLevel.HOLD
                rec_skill = "safe_park"
                ood_score = 0.92
                ood_abstain = True
                reason = f"roadblock_ahead(step={max_step:.3f}m)"
            elif max_step >= 0.048:
                cancel_prob = 0.82
                derate = DerateLevel.HOLD
                rec_skill = "stairs_60_up"
                ood_score = 0.85
                ood_abstain = True
                reason = f"steep_riser_ood(step={max_step:.3f}m)"
            elif min_drop <= -0.048:
                cancel_prob = 0.80
                derate = DerateLevel.HOLD
                rec_skill = "stairs_60_down"
                ood_score = 0.83
                ood_abstain = True
                reason = f"steep_drop_ood(drop={min_drop:.3f}m)"
            elif max_step >= 0.015 or abs(slope_deg) >= 6.0:
                cancel_prob = 0.25
                derate = DerateLevel.CAUTIOUS
                rec_skill = "stairs_40"
                ood_score = 0.20
                reason = f"stair_corridor(step={max_step:.3f}m)"
            elif side is not None and side.manip_phase == "RETREAT" and not side.cargo_in_bay_bounds:
                cancel_prob = 0.90
                derate = DerateLevel.HOLD
                rec_skill = "pickup_and_clamp"
                ood_score = 0.88
                ood_abstain = True
                reason = "pickup_missed_box"

        should_cancel = cancel_prob >= 0.65
        conformal_set = (
            ("safe_park", rec_skill)
            if ood_abstain
            else (rec_skill,)
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return System15Decision(
            backend_name=self.name,
            cancel_prob=cancel_prob,
            should_cancel=should_cancel,
            derate_level=derate,
            recommended_skill=rec_skill,
            conformal_set=conformal_set,
            ood_score=ood_score,
            ood_abstain=ood_abstain,
            latency_ms=dt_ms,
            reason=reason,
            raw_probs={
                "cancel": cancel_prob,
                "nominal": 1.0 - cancel_prob,
                "ood": ood_score,
            },
        )
