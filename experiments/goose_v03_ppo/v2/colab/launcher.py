"""Colab VM launcher with isolated per-worker configs, tier fallback, /content/venv312 bootstrap, and CU ledger."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from time import perf_counter
from typing import Any, Mapping, Sequence

from ..common.abi import shared_artifacts_root

COLAB_EXEC = Path(os.environ.get("COLAB_CLI_BIN") or (Path.home() / ".local/bin/colab-proxy-exec"))
GPU_TIERS: tuple[str, ...] = ("H100", "G4", "A100", "L4", "T4")
TPU_TIERS: tuple[str, ...] = ("V5E1", "V6E1")
SINGLE_SHAPE_TIERS: tuple[str, ...] = ("L4", "V5E1", "V6E1")
MAX_ACTIVE_ASSIGNMENTS = 3
PROVISION_LOCK_PATH = Path("/tmp/colab_provision.lock")
ASSIGN_TIMEOUT_S = 45.0


def effective_max_active_assignments() -> int:
    """Return runtime active-assignment ceiling, overridable via COLAB_MAX_ACTIVE_ASSIGNMENTS."""
    raw = os.environ.get("COLAB_MAX_ACTIVE_ASSIGNMENTS")
    if not raw:
        return MAX_ACTIVE_ASSIGNMENTS
    try:
        return max(1, int(raw))
    except ValueError:
        return MAX_ACTIVE_ASSIGNMENTS

BASE_CU_CAP = 400.0
EXTENDED_CU_CAP = 800.0
VERIFIER_SKILLS_FOR_EXTENSION = 2

REMOTE_ROOT = "/content/sai_lab"
REMOTE_VENV = "/content/venv312"
REMOTE_PYTHON = f"{REMOTE_VENV}/bin/python"
PINNED_REMOTE_PACKAGES: tuple[str, ...] = (
    "mujoco==3.15.0",
    "mujoco-warp==3.15.0",
    "warp-lang==1.15.0",
    "rsl-rl-lib==5.0.1",
    "torch==2.9.1",
    "onnx",
    "onnxruntime",
    "scipy",
    "tensordict",
)
DEFAULT_OVERLAY_ROOT = Path(
    os.environ.get("GOOSE_OVERLAY_ROOT")
    or (Path.home() / ".local/share/sai_lab/runtime_overlays/goose_source007_plane315_001")
)
PROXY_ENV_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")


class ColabProvisionError(RuntimeError):
    """Raised when all Colab GPU tiers fail allocation or timeout."""


class ColabBudgetExceeded(RuntimeError):
    """Raised when cumulative Colab CU usage reaches the dynamic or hard cap."""


def proxy_free_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Strip proxy env vars before calling ssh/rsync against Colab ProxyCommand hosts."""
    env = dict(os.environ if base is None else base)
    for key in PROXY_ENV_KEYS:
        env.pop(key, None)
    return env


def default_ledger_path() -> Path:
    return shared_artifacts_root() / "colab_ledger.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_colab_cli(
    args: Sequence[str],
    *,
    config_path: Path | None = None,
    timeout: float | None = 30.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(COLAB_EXEC)]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    cmd.extend(args)
    env = None
    if args and args[0] == "new":
        env = dict(os.environ)
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "60")
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)


def parse_usage_output(text: str) -> dict[str, Any]:
    balance_m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", text)
    rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", text)
    assign_m = re.search(r"Active assignments:\s*([0-9]+)", text)
    return {
        "balance_cu": float(balance_m.group(1)) if balance_m else None,
        "usage_rate_cu_hr": float(rate_m.group(1)) if rate_m else None,
        "active_assignments": int(assign_m.group(1)) if assign_m else None,
        "raw": text.strip(),
    }


def colab_usage(config_path: Path | None = None) -> dict[str, Any]:
    proc = _run_colab_cli(["usage"], config_path=config_path, timeout=30.0)
    if proc.returncode != 0:
        raise RuntimeError(f"colab usage failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    return parse_usage_output(proc.stdout)


def _parse_session_lines(text: str) -> list[dict[str, str]]:
    parsed = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("[colab]"):
            continue
        # Example: "[?] gpu-g4-s-use5a0-e1ysg5uubqvn | Hardware: G4 | Shape: Standard | Variant: GPU"
        m = re.match(r"^\[([^\]]+)\]\s+(\S+)(.*)$", line)
        if m:
            parsed.append({"label": m.group(1), "endpoint": m.group(2), "detail": m.group(3).strip(), "raw": line})
        else:
            parsed.append({"label": "", "endpoint": line.split()[0], "detail": "", "raw": line})
    return parsed


def colab_sessions(config_path: Path | None = None) -> dict[str, Any]:
    proc = _run_colab_cli(["sessions"], config_path=config_path, timeout=30.0)
    if proc.returncode != 0:
        raise RuntimeError(f"colab sessions failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    text = (proc.stdout + "\n" + proc.stderr).strip()
    if "No active sessions found" in text:
        return {"count": 0, "sessions": [], "parsed": [], "raw": text}
    parsed = _parse_session_lines(proc.stdout)
    lines = [item["raw"] for item in parsed]
    return {"count": len(lines), "sessions": lines, "parsed": parsed, "raw": text}


def count_verified_skills(artifacts_root: Path | None = None) -> int:
    """Count distinct V2 skills with passing verifier JSON receipts."""
    root = artifacts_root or shared_artifacts_root()
    passed_skills: set[str] = set()
    for candidate in ("eval", "verifier"):
        sub = root / candidate
        if not sub.is_dir():
            continue
        for path in sub.glob("*.json"):
            try:
                data = json.loads(path.read_text())
                if data.get("pass") is True and isinstance(data.get("skill"), str):
                    passed_skills.add(data["skill"])
            except (OSError, ValueError, TypeError):
                continue
    return len(passed_skills)


class ColabLedger:
    """Thread/process-safe JSONL CU tracker with dynamic 400 -> 800 CU cap policy."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_ledger_path()
        self.lock_path = self.path.with_suffix(".jsonl.lock")

    def read_events(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
        return rows

    def cumulative_spent_cu(self, *, current_balance_cu: float | None = None) -> float:
        events = self.read_events()
        balances: list[float] = []
        for row in events:
            ev = row.get("event")
            val = row.get("balance_after_cu") if ev == "session_end" else row.get("balance_before_cu")
            if val is None and ev == "session_end":
                val = row.get("balance_before_cu")
            if isinstance(val, (int, float)):
                balances.append(float(val))
        if current_balance_cu is not None:
            balances.append(float(current_balance_cu))
        if balances:
            spent = 0.0
            segment_min = balances[0]
            for bal in balances[1:]:
                if bal < segment_min:
                    spent += segment_min - bal
                    segment_min = bal
                elif bal > segment_min + 50.0:
                    # Account CU top-up: preserve prior spend and reset baseline.
                    segment_min = bal
            return spent
        total = 0.0
        for row in events:
            if row.get("event") == "session_end":
                total += max(0.0, float(row.get("cu_spent", 0.0)))
        return total

    def active_cap(self, verified_skills: int | None = None) -> tuple[float, int]:
        count = count_verified_skills() if verified_skills is None else int(verified_skills)
        cap = EXTENDED_CU_CAP if count >= VERIFIER_SKILLS_FOR_EXTENSION else BASE_CU_CAP
        return min(cap, EXTENDED_CU_CAP), count

    def check_budget(self, verified_skills: int | None = None) -> dict[str, Any]:
        spent = self.cumulative_spent_cu()
        cap, count = self.active_cap(verified_skills)
        if spent >= EXTENDED_CU_CAP:
            raise ColabBudgetExceeded(
                f"Hard Colab cap reached: cumulative spent {spent:.2f} CU >= {EXTENDED_CU_CAP:.2f} CU"
            )
        if spent >= cap:
            raise ColabBudgetExceeded(
                f"Base Colab cap reached: cumulative spent {spent:.2f} CU >= {cap:.2f} CU "
                f"(verified_skills={count} < {VERIFIER_SKILLS_FOR_EXTENSION} required for 800 CU extension)"
            )
        return {
            "cumulative_cu_spent": spent,
            "cap_cu": cap,
            "remaining_cu": cap - spent,
            "verified_skills": count,
        }

    def append(self, event: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a", encoding="utf-8") as lock:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(dict(event), allow_nan=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(lock, fcntl.LOCK_UN)


def stop_session(session: str, config_path: Path) -> bool:
    proc = _run_colab_cli(["stop", "-s", session], config_path=config_path, timeout=30.0)
    return proc.returncode == 0


@dataclass
class TierAttempt:
    tier: str
    ok: bool
    returncode: int | None
    elapsed_s: float
    detail: str


class ColabSession:
    """Managed Colab VM session with isolated /tmp/colab_<worker>.json config, tier fallback, and CU ledger."""

    def __init__(
        self,
        worker: str,
        *,
        tiers: Sequence[str] = GPU_TIERS,
        assign_timeout_s: float = ASSIGN_TIMEOUT_S,
        high_mem: bool = False,
        ledger: ColabLedger | None = None,
        verified_skills: int | None = None,
        identity_path: Path | None = None,
    ) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", worker):
            raise ValueError(f"Invalid worker name {worker!r}")
        self.worker = worker
        self.session = f"goose-{worker}"
        self.config_path = Path(f"/tmp/colab_{worker}.json")
        self.tiers = tuple(tiers)
        self.assign_timeout_s = float(assign_timeout_s)
        self.high_mem = bool(high_mem)
        self.ledger = ledger or ColabLedger()
        self.verified_skills = verified_skills
        self.identity_path = identity_path or (Path.home() / ".ssh/id_ed25519")

        self.active_tier: str | None = None
        self.attempts: list[TierAttempt] = []
        self.usage_before: dict[str, Any] | None = None
        self.usage_after: dict[str, Any] | None = None
        self.budget_before: dict[str, Any] | None = None
        self._started = False
        self._last_ssh_end = 0.0
        self._before_endpoints: set[str] = set()
        self._failed_tiers: set[str] = set()

    def ssh_proxy_command(self, *, force: bool = False) -> str:
        force_flag = " --force" if force else ""
        return (
            f"{shlex.quote(str(COLAB_EXEC))} --config {shlex.quote(str(self.config_path))} "
            f"ssh --proxy-mode{force_flag} -s {shlex.quote(self.session)}"
        )

    def ssh_base_args(self, *, force: bool = False) -> list[str]:
        return [
            "ssh",
            "-o", f"ProxyCommand={self.ssh_proxy_command(force=force)}",
            "-i", str(self.identity_path),
            "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-o", "LogLevel=ERROR",
        ]

    def exit_trap_shell_cmd(self) -> str:
        return (
            f"trap '{shlex.quote(str(COLAB_EXEC))} --config {shlex.quote(str(self.config_path))} "
            f"stop -s {shlex.quote(self.session)} >/dev/null 2>&1 || true' EXIT"
        )

    def _known_other_config_endpoints(self) -> set[str]:
        endpoints: set[str] = set()
        for cfg in Path("/tmp").glob("colab_*.json"):
            if cfg == self.config_path:
                continue
            try:
                text = cfg.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            endpoints.update(re.findall(r"\b(?:gpu|tpu|m)-(?:[a-z0-9]+-)+[a-z0-9]+\b", text))
        return endpoints

    @staticmethod
    def _endpoint_matches_tiers(item: Mapping[str, str], tiers: set[str]) -> bool:
        if not tiers:
            return True
        ep = item.get("endpoint", "").lower()
        detail = item.get("detail", "")
        for tier in tiers:
            if tier in ("CPU", "CPU_HIGHMEM"):
                if ep.startswith("m-") or "Hardware: CPU" in detail:
                    return True
            elif tier in TPU_TIERS:
                if f"Hardware: {tier}" in detail or ep.startswith(f"tpu-{tier.lower()}-"):
                    return True
            elif f"Hardware: {tier}" in detail or ep.startswith(f"gpu-{tier.lower()}-"):
                return True
        return False

    def _cleanup_orphaned_endpoints(self, before_endpoints: set[str], *, only_unlabeled: bool = False) -> None:
        if not only_unlabeled:
            stop_session(self.session, self.config_path)
        try:
            current = colab_sessions(self.config_path).get("parsed", [])
        except Exception:
            return
        other_endpoints = self._known_other_config_endpoints()
        for item in current:
            ep = item.get("endpoint")
            if not ep or ep in before_endpoints or ep in other_endpoints:
                continue
            if only_unlabeled:
                if item.get("label") != "?":
                    continue
                if self._failed_tiers and not self._endpoint_matches_tiers(item, self._failed_tiers):
                    continue
            stop_session(ep, self.config_path)

    def _new_cmd_for_tier(self, tier: str) -> list[str]:
        if tier == "CPU":
            return ["new", "-s", self.session]
        if tier == "CPU_HIGHMEM":
            return ["new", "-s", self.session, "--high-mem"]
        if tier in TPU_TIERS:
            return ["new", "-s", self.session, "--tpu", tier]
        cmd = ["new", "-s", self.session, "--gpu", tier]
        if self.high_mem and tier not in SINGLE_SHAPE_TIERS:
            cmd.append("--high-mem")
        return cmd

    def start(self) -> "ColabSession":
        self.budget_before = self.ledger.check_budget(self.verified_skills)
        self.attempts.clear()
        self._failed_tiers.clear()

        with PROVISION_LOCK_PATH.open("a+", encoding="utf-8") as lock_fh:
            if fcntl is not None:
                fcntl.flock(lock_fh, fcntl.LOCK_EX)
            try:
                self.usage_before = colab_usage(self.config_path)
                active = self.usage_before.get("active_assignments")
                max_active = effective_max_active_assignments()
                if active is not None and int(active) >= max_active:
                    raise ColabProvisionError(
                        f"Colab {max_active}/{max_active} active assignments busy; retry after a slot frees"
                    )
                try:
                    before_endpoints = {item["endpoint"] for item in colab_sessions(self.config_path).get("parsed", [])}
                except Exception:
                    before_endpoints = set()
                self._before_endpoints = before_endpoints

                for idx, tier in enumerate(self.tiers):
                    t0 = perf_counter()
                    cmd = self._new_cmd_for_tier(tier)
                    try:
                        proc = _run_colab_cli(cmd, config_path=self.config_path, timeout=self.assign_timeout_s)
                        elapsed = perf_counter() - t0
                        msg = (proc.stdout + "\n" + proc.stderr).strip()
                        if proc.returncode == 0:
                            self.active_tier = tier
                            self.attempts.append(TierAttempt(tier, True, 0, elapsed, msg))
                            self._started = True
                            if self._failed_tiers:
                                # Delayed assignments from timed-out tier attempts can finish seconds later.
                                time.sleep(min(2.0, max(0.0, self.assign_timeout_s / 30.0)))
                                self._cleanup_orphaned_endpoints(self._before_endpoints, only_unlabeled=True)
                            self.ledger.append({
                                "event": "session_start",
                                "timestamp": _utc_now(),
                                "worker": self.worker,
                                "session": self.session,
                                "tier": tier,
                                "config_path": str(self.config_path),
                                "balance_before_cu": self.usage_before.get("balance_cu"),
                                "budget_cap_cu": self.budget_before["cap_cu"],
                                "cumulative_before_cu": self.budget_before["cumulative_cu_spent"],
                            })
                            return self
                        self.attempts.append(TierAttempt(tier, False, proc.returncode, elapsed, msg))
                        self._failed_tiers.add(tier)
                    except subprocess.TimeoutExpired:
                        elapsed = perf_counter() - t0
                        self.attempts.append(
                            TierAttempt(tier, False, None, elapsed, f"Timed out after {self.assign_timeout_s:.1f}s")
                        )
                        self._failed_tiers.add(tier)
                    # Ensure no orphaned assignment remains on failed/timed-out assign (check server endpoints too)
                    self._cleanup_orphaned_endpoints(self._before_endpoints)
                    if idx + 1 < len(self.tiers) and not os.environ.get("PYTEST_CURRENT_TEST"):
                        time.sleep(1.5)
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_fh, fcntl.LOCK_UN)

        summary = "; ".join(f"{a.tier}: {a.detail[:160]}" for a in self.attempts)
        raise ColabProvisionError(f"Failed to provision Colab GPU across tiers {self.tiers}: {summary}")

    def stop(self) -> dict[str, Any]:
        stopped = stop_session(self.session, self.config_path) if self._started else False
        if self._failed_tiers:
            time.sleep(min(1.0, max(0.0, self.assign_timeout_s / 45.0)))
            self._cleanup_orphaned_endpoints(self._before_endpoints, only_unlabeled=True)
        try:
            self.usage_after = colab_usage(self.config_path)
        except Exception as exc:
            self.usage_after = {"balance_cu": None, "error": str(exc)}
        sessions_info = colab_sessions(self.config_path)

        b0 = (self.usage_before or {}).get("balance_cu")
        b1 = (self.usage_after or {}).get("balance_cu")
        spent = max(0.0, float(b0 - b1)) if (b0 is not None and b1 is not None) else 0.0
        if self._started:
            cum_after = (
                self.ledger.cumulative_spent_cu(current_balance_cu=float(b1))
                if b1 is not None
                else self.ledger.cumulative_spent_cu() + spent
            )
            self.ledger.append({
                "event": "session_end",
                "timestamp": _utc_now(),
                "worker": self.worker,
                "session": self.session,
                "tier": self.active_tier,
                "stop_ok": stopped,
                "active_sessions_after_stop": sessions_info["count"],
                "balance_before_cu": b0,
                "balance_after_cu": b1,
                "cu_spent": spent,
                "cumulative_after_cu": cum_after,
            })
            self._started = False
        return {
            "stopped": stopped,
            "sessions_after_stop": sessions_info,
            "usage_before": self.usage_before,
            "usage_after": self.usage_after,
            "cu_spent": spent,
        }

    def __enter__(self) -> "ColabSession":
        return self.start()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.stop()

    def _respect_ssh_cooldown(self, min_gap_s: float = 3.5) -> None:
        if self._last_ssh_end > 0.0:
            gap = perf_counter() - self._last_ssh_end
            if gap < min_gap_s:
                import time
                time.sleep(min_gap_s - gap)

    def run_ssh(self, remote_cmd: str, *, timeout: float = 300.0, check: bool = True, retries: int = 4) -> subprocess.CompletedProcess[str]:
        if not self._started:
            raise RuntimeError("ColabSession is not active")
        last_proc = None
        for attempt in range(retries):
            self._respect_ssh_cooldown()
            cmd = [*self.ssh_base_args(force=(attempt > 0)), "root@colab", remote_cmd]
            proc = subprocess.run(cmd, env=proxy_free_env(), capture_output=True, text=True, timeout=timeout, check=False)
            self._last_ssh_end = perf_counter()
            last_proc = proc
            if proc.returncode == 0 or (proc.returncode != 255 and "429" not in (proc.stderr or "")):
                break
            if attempt + 1 < retries:
                import time
                time.sleep(4.0 * (attempt + 1))
        assert last_proc is not None
        if check and last_proc.returncode != 0:
            raise RuntimeError(
                f"Remote SSH failed ({last_proc.returncode}): {remote_cmd}\nSTDOUT:\n{last_proc.stdout}\nSTDERR:\n{last_proc.stderr}"
            )
        return last_proc

    def rsync_to_remote(
        self,
        local_src: Path | str,
        remote_dst: str,
        *,
        excludes: Sequence[str] = ("__pycache__", "*.pyc", ".pytest_cache"),
        delete: bool = True,
        copy_links: bool = False,
        timeout: float = 300.0,
        retries: int = 4,
    ) -> None:
        if not self._started:
            raise RuntimeError("ColabSession is not active")
        src_str = str(local_src).rstrip("/") + "/"
        dst_str = remote_dst.rstrip("/") + "/"
        last_proc = None
        for attempt in range(retries):
            self._respect_ssh_cooldown()
            ssh_transport = " ".join(shlex.quote(arg) for arg in self.ssh_base_args(force=(attempt > 0)))
            cmd = ["rsync", "-azL" if copy_links else "-az"]
            if delete:
                cmd.append("--delete")
            for pat in excludes:
                cmd.extend(["--exclude", pat])
            cmd.extend(["-e", ssh_transport, src_str, f"root@colab:{dst_str}"])
            proc = subprocess.run(cmd, env=proxy_free_env(), capture_output=True, text=True, timeout=timeout, check=False)
            self._last_ssh_end = perf_counter()
            last_proc = proc
            if proc.returncode == 0:
                return
            if attempt + 1 < retries and (proc.returncode == 255 or "429" in (proc.stderr or "")):
                import time
                time.sleep(4.0 * (attempt + 1))
            else:
                break
        assert last_proc is not None
        raise RuntimeError(
            f"rsync failed ({last_proc.returncode}) for {src_str} -> {dst_str}\n"
            f"STDOUT:\n{last_proc.stdout}\nSTDERR:\n{last_proc.stderr}"
        )


def bootstrap_remote_venv(session: ColabSession, *, timeout: float = 420.0) -> dict[str, Any]:
    """Bootstrap isolated /content/venv312 with Python 3.12, prepare /content/sai_lab, and verify wheels."""
    pkgs = " ".join(shlex.quote(p) for p in PINNED_REMOTE_PACKAGES)
    script = f"""
set -euo pipefail
mkdir -p {shlex.quote(REMOTE_ROOT)}/experiments {shlex.quote(REMOTE_ROOT)}/overlays {shlex.quote(REMOTE_ROOT)}/Bevy_Sim2Sim/artifacts/goose_v03r3_280_handoff_20261130/bundle
UV_BIN="$(command -v uv || echo /usr/local/bin/uv)"
if [[ ! -x "$UV_BIN" ]]; then
  echo "ERROR: uv not found at /usr/local/bin/uv or PATH" >&2
  exit 2
fi
if [[ ! -x {shlex.quote(REMOTE_PYTHON)} ]]; then
  if ! "$UV_BIN" venv --python 3.12 {shlex.quote(REMOTE_VENV)}; then
    "$UV_BIN" python install 3.12
    "$UV_BIN" venv --python 3.12 {shlex.quote(REMOTE_VENV)}
  fi
fi
"$UV_BIN" pip install --python {shlex.quote(REMOTE_PYTHON)} {pkgs}
{shlex.quote(REMOTE_PYTHON)} -c "
import json, platform, importlib.metadata as md
import torch, mujoco, warp, mujoco_warp, rsl_rl, onnx, onnxruntime, scipy, tensordict
print(json.dumps({{
    'arch': platform.machine(),
    'python': platform.python_version(),
    'cuda_available': torch.cuda.is_available(),
    'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'gpu_count': torch.cuda.device_count(),
    'torch': torch.__version__,
    'mujoco': mujoco.__version__,
    'mujoco_warp': getattr(mujoco_warp, '__version__', md.version('mujoco-warp')),
    'warp': warp.__version__,
    'rsl_rl_lib': md.version('rsl-rl-lib'),
    'onnx': onnx.__version__,
    'onnxruntime': onnxruntime.__version__,
}}))
"
"""
    proc = session.run_ssh(f"bash -lc {shlex.quote(script)}", timeout=timeout)
    last_line = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")][-1]
    return json.loads(last_line)


def sync_payload(
    session: ColabSession,
    *,
    repo_root: Path | None = None,
    overlay_root: Path = DEFAULT_OVERLAY_ROOT,
) -> dict[str, Any]:
    """Sync ~25MB training payload in ONE rsync call (bundle/sailab, experiments/goose_v03_ppo, plane315)."""
    from tempfile import TemporaryDirectory

    root = Path(__file__).resolve().parents[4] if repo_root is None else Path(repo_root)
    sailab_src = root / "Bevy_Sim2Sim/artifacts/goose_v03r3_280_handoff_20261130/bundle/sailab"
    v03_src = root / "experiments/goose_v03_ppo"
    v02_vla_src = root / "experiments/goose_v02_vla"
    for p in (sailab_src, v03_src, overlay_root):
        if not p.is_dir():
            raise FileNotFoundError(f"Required payload directory missing: {p}")

    remote_overlay = f"{REMOTE_ROOT}/overlays/goose_source007_plane315_001"
    with TemporaryDirectory(prefix="goose_payload_") as stage_dir:
        stage = Path(stage_dir)
        (stage / "Bevy_Sim2Sim/artifacts/goose_v03r3_280_handoff_20261130/bundle").mkdir(parents=True)
        (stage / "experiments").mkdir(parents=True)
        (stage / "overlays").mkdir(parents=True)
        (stage / "experiments/__init__.py").write_text("", encoding="utf-8")
        os.symlink(sailab_src, stage / "Bevy_Sim2Sim/artifacts/goose_v03r3_280_handoff_20261130/bundle/sailab")
        os.symlink(v03_src, stage / "experiments/goose_v03_ppo")
        if v02_vla_src.is_dir():
            os.symlink(v02_vla_src, stage / "experiments/goose_v02_vla")
        os.symlink(overlay_root, stage / "overlays/goose_source007_plane315_001")

        session.rsync_to_remote(
            stage,
            REMOTE_ROOT,
            copy_links=True,
            delete=True,
            excludes=("__pycache__", "*.pyc", ".pytest_cache", "*.mp4", "*.jpg", "*.npz", "*.pt", "*.onnx"),
        )

    return {
        "remote_root": REMOTE_ROOT,
        "remote_pythonpath": f"{REMOTE_ROOT}:{remote_overlay}",
        "payload_size_mb": "single_rsync_synced",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", default="infra")
    parser.add_argument("--usage", action="store_true")
    parser.add_argument("--sessions", action="store_true")
    parser.add_argument("--budget", action="store_true")
    args = parser.parse_args()
    cfg = Path(f"/tmp/colab_{args.worker}.json")
    if args.usage:
        print(json.dumps(colab_usage(cfg), indent=2))
    if args.sessions:
        print(json.dumps(colab_sessions(cfg), indent=2))
    if args.budget:
        print(json.dumps(ColabLedger().check_budget(), indent=2))


if __name__ == "__main__":
    main()
