"""Deterministic physical measurements for finite alternating foot placements.

This is a local measurement, not a robot or walking release gate. Input poses,
forces and sole sites must be sampled at the same native 200 Hz solve.
"""
from __future__ import annotations

import numpy as np

DT = 0.005
SIDES = ("left", "right")


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def landing_events(arrays, soles, heading, onset, end) -> list[dict]:
    """Return distinct loaded foot placements with original physical sample indices.

    ``arrays`` is RawTrace.arrays(), ``soles`` are its pre-solve foot-center
    sites (N,2,3), and ``heading`` is the fixed world XY task direction.
    A supported clear swing requires >=4 consecutive 5ms samples, swing force
    <0.5N, mesh clearance >5mm and the other foot >10N. Near-ground no-force
    samples may follow that swing before the first >5N landing. Multiple clear
    fragments before the same loaded landing are merged, rather than counted
    as multiple placements. Forty/eighty/120ms impulses begin with the landing
    solve. Local ``qualified`` requires >5mm forward motion from the first air
    sample, >=5mm forward lead over the other foot, >=20ms continuously taking
    more than 10N and more load than the other foot within 120ms, complete
    120ms observation, and no forbidden/self contact through that interval.
    It deliberately does not replace full-trace safety or any release gate.
    """
    t = np.asarray(arrays["time"], dtype=float)
    force = np.asarray(arrays["foot_force"], dtype=float)
    clearance = np.asarray(arrays["clearance"], dtype=float)
    forbidden = np.asarray(arrays["forbidden_force"], dtype=float)
    penetration = np.asarray(arrays["self_penetration"], dtype=float)
    sites = np.asarray(soles, dtype=float)
    direction = np.asarray(heading, dtype=float)
    if (t.ndim != 1 or len(t) < 2 or force.shape != (len(t), 2)
            or clearance.shape != (len(t), 2) or sites.shape != (len(t), 2, 3)
            or forbidden.shape != t.shape or penetration.shape != t.shape
            or direction.shape != (2,) or not np.isfinite(direction).all()
            or np.linalg.norm(direction) < 1e-12 or not np.isfinite(onset)
            or not np.isfinite(end) or onset >= end):
        raise ValueError("Invalid gait measurement input shapes or interval")
    if (not all(np.isfinite(x).all() for x in (t, force, clearance, sites, forbidden, penetration))
            or not np.allclose(np.diff(t), DT, rtol=0., atol=1e-8)):
        raise ValueError("Expected finite contiguous native 5ms physical samples")
    direction = direction / np.linalg.norm(direction)
    valid = (t >= onset - 1e-9) & (t < end - 1e-9)
    groups = {}
    for side in (0, 1):
        swing = valid & (force[:, side] < .5) & (clearance[:, side] > .005)
        swing &= force[:, 1-side] > 10.
        for lo, hi in _runs(swing):
            if hi-lo < 4:
                continue
            future = np.flatnonzero(valid[hi:] & (force[hi:, side] > 5.))
            if not len(future):
                continue
            touchdown = hi + int(future[0])
            # A low-clearance interval is allowed only while the swing foot
            # remains unloaded. Do not jump across an intervening contact.
            if np.any(force[hi:touchdown, side] > .5):
                continue
            groups.setdefault((side, touchdown), []).append((int(lo), int(hi)))
    events = []
    for (side, td), segments in groups.items():
        segments.sort()
        first = segments[0][0]
        advance = float((sites[td, side, :2] - sites[first, side, :2]) @ direction)
        lead = float((sites[td, side, :2] - sites[td, 1-side, :2]) @ direction)
        available = min(len(t)-td, max(0, int(np.searchsorted(t, end - 1e-9) - td)))
        count = int(min(24, available))
        landed = force[td:td+count]
        domination = (landed[:, side] > 10.) & (landed[:, side] > landed[:, 1-side])
        dominant = _runs(domination)
        longest = max((hi-lo for lo, hi in dominant), default=0)
        impulses = {}
        for ms in (40, 80, 120):
            samples = ms // 5
            impulses[f"impulse_{ms}ms_n_s"] = (
                float(force[td:td+samples, side].sum() * DT) if available >= samples else None)
        safe = bool(count == 24 and np.all(forbidden[td:td+24] <= .5)
                    and np.all(penetration[td:td+24] >= -1e-6))
        safe_during_placement = bool(
            safe and np.all(forbidden[first:td+24] <= .5)
            and np.all(penetration[first:td+24] >= -1e-6))
        events.append({
            "foot": SIDES[side], "air_start_index": first, "air_start_s": float(t[first]),
            "air_fragments": [{"start_index": lo, "end_exclusive_index": hi,
                               "duration_s": (hi-lo)*DT} for lo, hi in segments],
            "touchdown_index": int(td), "touchdown_input_s": float(t[td]),
            "touchdown_post_s": float(t[td] + DT), "landing_force_n": force[td].tolist(),
            "swing_forward_m": advance, "lead_over_other_m": lead,
            "ahead_at_least_5mm": bool(lead >= .005),
            "new_foot_dominant_20ms": bool(longest >= 4),
            "new_foot_dominant_longest_s": longest*DT,
            "new_foot_dominant_runs": [{"start_index": int(td+lo),
                                         "end_exclusive_index": int(td+hi),
                                         "duration_s": (hi-lo)*DT} for lo, hi in dominant],
            "post_observed_samples": count, "post_120ms_complete": bool(count == 24),
            "post_120ms_no_forbidden_or_self": safe,
            "placement_no_forbidden_or_self": safe_during_placement,
            "qualified": bool(advance > .005 and lead >= .005 and longest >= 4
                              and safe_during_placement),
            **impulses,
        })
    return sorted(events, key=lambda e: (e["touchdown_index"], e["foot"]))
