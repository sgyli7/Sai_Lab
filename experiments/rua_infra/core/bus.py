"""Lock-free latest-frame overwrite ring & System 2 event wakeup queue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
import time
from typing import Any

import numpy as np

from .protocol import CargoManipSideband, RuaSystem15Snapshot, System15Decision


@dataclass(frozen=True)
class ObservationFrame:
    """Synchronized multimodal frame & structured state produced at 15-20 Hz."""

    seq: int
    tick_seq: int
    sim_time_s: float
    wall_ts_ms: int
    main_rgb: np.ndarray | None
    wrist_rgb: np.ndarray | None
    snapshot: RuaSystem15Snapshot
    sideband: CargoManipSideband | None = None
    task_epoch: int = 0
    cmd_seq: int = 0
    issued_wall_ms: int = 0
    expires_wall_ms: int = 0


class LatestObservationBus:
    """Thread-safe double-buffered latest-frame overwrite ring.

    Writers (the 50 Hz physics/control loop) overwrite the front slot with zero
    blocking or queue backlog. Readers (System 1.5 at 10-20 Hz) always see the
    freshest consistent ObservationFrame.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: ObservationFrame | None = None
        self._published_count: int = 0
        self._read_count: int = 0
        self._last_read_seq: int = -1

    def publish(
        self,
        *,
        tick_seq: int,
        sim_time_s: float,
        wall_ts_ms: int | None = None,
        main_rgb: np.ndarray | None,
        wrist_rgb: np.ndarray | None,
        snapshot: RuaSystem15Snapshot,
        sideband: CargoManipSideband | None = None,
        task_epoch: int = 0,
        cmd_seq: int = 0,
        issued_wall_ms: int = 0,
        expires_wall_ms: int = 0,
    ) -> ObservationFrame:
        ts_ms = int(time.time() * 1000) if wall_ts_ms is None else int(wall_ts_ms)
        main_copy = None if main_rgb is None else np.ascontiguousarray(main_rgb, dtype=np.uint8)
        wrist_copy = None if wrist_rgb is None else np.ascontiguousarray(wrist_rgb, dtype=np.uint8)
        with self._lock:
            seq = self._published_count + 1
            frame = ObservationFrame(
                seq=seq,
                tick_seq=int(tick_seq),
                sim_time_s=float(sim_time_s),
                wall_ts_ms=ts_ms,
                main_rgb=main_copy,
                wrist_rgb=wrist_copy,
                snapshot=snapshot,
                sideband=sideband,
                task_epoch=int(task_epoch),
                cmd_seq=int(cmd_seq),
                issued_wall_ms=int(issued_wall_ms),
                expires_wall_ms=int(expires_wall_ms),
            )
            self._latest = frame
            self._published_count = seq
            return frame

    def read_latest(self, *, only_if_newer: bool = False) -> ObservationFrame | None:
        with self._lock:
            frame = self._latest
            if frame is None:
                return None
            if only_if_newer and frame.seq <= self._last_read_seq:
                return None
            self._last_read_seq = frame.seq
            self._read_count += 1
            return frame

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "published": self._published_count,
                "reads": self._read_count,
                "latest_seq": self._latest.seq if self._latest else 0,
            }


@dataclass(frozen=True)
class WakeupEvent:
    """Event packet delivered to Layer 3 System 2 only on anomaly/terminal state."""

    event_id: int
    trigger_kind: str  # "OOD_ABSTAIN" | "SAFE_HOLD" | "GOAL_TERMINAL" | "HUMAN_OVERRIDE"
    reason: str
    frame: ObservationFrame
    decision: System15Decision | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class System2WakeupQueue:
    """Event-triggered wakeup channel ensuring 0 tok/s during nominal execution."""

    def __init__(self, *, min_cooldown_s: float = 0.8, maxlen: int = 32) -> None:
        self._lock = threading.Lock()
        self._queue: deque[WakeupEvent] = deque(maxlen=maxlen)
        self._min_cooldown_s = float(min_cooldown_s)
        self._last_trigger_sim_s: float = -1e9
        self._last_trigger_key: tuple[str, str] | None = None
        self._counter: int = 0
        self._total_triggers: int = 0

    def trigger(
        self,
        *,
        trigger_kind: str,
        reason: str,
        frame: ObservationFrame,
        decision: System15Decision | None = None,
        bypass_cooldown: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> WakeupEvent | None:
        key = (str(trigger_kind), str(reason))
        sim_t = float(frame.sim_time_s)
        with self._lock:
            if (
                not bypass_cooldown
                and self._last_trigger_key == key
                and (sim_t - self._last_trigger_sim_s) < self._min_cooldown_s
            ):
                return None
            self._counter += 1
            self._total_triggers += 1
            self._last_trigger_sim_s = sim_t
            self._last_trigger_key = key
            ev = WakeupEvent(
                event_id=self._counter,
                trigger_kind=str(trigger_kind),
                reason=str(reason),
                frame=frame,
                decision=decision,
                metadata=dict(metadata or {}),
            )
            self._queue.append(ev)
            return ev

    def pop_next(self) -> WakeupEvent | None:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def pop_latest_coalesced(self) -> WakeupEvent | None:
        with self._lock:
            if not self._queue:
                return None
            latest = self._queue[-1]
            self._queue.clear()
            return latest

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    @property
    def total_triggers(self) -> int:
        with self._lock:
            return self._total_triggers
