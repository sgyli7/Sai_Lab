"""Coordinated Colab Slot Scheduler & Safety Guard for RUA Infra.

Coexists cleanly with concurrent Goose V0.3R3 PPO training sessions:
1. All sessions created here use the strict ``rua-`` name prefix and an
   isolated config file (``--config /tmp/rua_<job>.json``).
2. NEVER calls ``stop --all`` and NEVER stops or mutates any non-``rua-`` session.
3. Fast-fail capacity waterfall (``TIMEOUT=30, RETRIES=0``):
   - ``heavy`` tier: ``G4 -> H100 -> A100 --high-mem -> L4``
   - ``throughput`` tier: ``L4 -> T4`` (keeps high-VRAM GPUs free for Goose PPO).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any


COLAB_EXEC = "/home/sai/.local/bin/colab-proxy-exec"
HEAVY_WATERFALL: tuple[tuple[str, bool], ...] = (
    ("G4", False),
    ("H100", False),
    ("A100", True),
    ("L4", False),
)
THROUGHPUT_WATERFALL: tuple[tuple[str, bool], ...] = (
    ("L4", False),
    ("T4", False),
)
HIGH_DEMAND_GPUS = frozenset({"G4", "H100", "A100"})


@dataclass(frozen=True)
class ColabSessionInfo:
    name: str
    hardware: str
    shape: str
    variant: str
    is_rua_owned: bool
    raw_line: str


@dataclass(frozen=True)
class ColabUsageReport:
    balance_cu: float
    usage_rate_per_hr: float
    active_assignments: int
    sessions: tuple[ColabSessionInfo, ...] = ()
    foreign_high_gpu_count: int = 0
    rua_sessions: tuple[ColabSessionInfo, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "balance_cu": self.balance_cu,
            "usage_rate_per_hr": self.usage_rate_per_hr,
            "active_assignments": self.active_assignments,
            "foreign_high_gpu_count": self.foreign_high_gpu_count,
            "rua_sessions": [s.__dict__ for s in self.rua_sessions],
            "all_sessions": [s.__dict__ for s in self.sessions],
        }


def _run_wsl_bash(cmd: str, *, timeout_s: float = 45.0) -> subprocess.CompletedProcess[str]:
    if sys.platform == "win32":
        full_cmd = ["wsl", "-d", "Ubuntu-24.04", "-u", "sai", "--", "bash", "-lc", cmd]
    else:
        full_cmd = ["bash", "-lc", cmd]
    return subprocess.run(
        full_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )


def win_to_wsl_path(path: Path | str) -> str:
    p = Path(path).resolve()
    s = str(p)
    if sys.platform != "win32":
        return s
    # Convert S:\Works\... -> /mnt/s/Works/...
    drive = p.drive.rstrip(":").lower()
    rel = s[len(p.drive) :].lstrip("\\/").replace("\\", "/")
    return f"/mnt/{drive}/{rel}"


class ColabSlotCoordinator:
    """Manages ``rua-*`` Colab sessions safely without disturbing Goose sessions."""

    def __init__(self, *, job_tag: str = "default") -> None:
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]", "-", str(job_tag)).strip("-") or "default"
        self.job_tag = safe_tag
        self.config_path = f"/tmp/rua_{safe_tag}.json"

    def _colab_cmd(self, subcmd: str, *, fast_fail: bool = False) -> str:
        prefix = "COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=30 " if fast_fail else ""
        return f"{prefix}{COLAB_EXEC} --config {shlex.quote(self.config_path)} {subcmd}"

    @staticmethod
    def validate_rua_session_name(name: str) -> str:
        s = str(name).strip()
        if not s.startswith("rua-"):
            raise ValueError(f"Refusing to operate on non-rua session {name!r}; must start with 'rua-'")
        return s

    def audit(self) -> ColabUsageReport:
        res = _run_wsl_bash(f"{COLAB_EXEC} usage && echo '===SESSIONS===' && {COLAB_EXEC} sessions", timeout_s=35.0)
        if res.returncode != 0:
            raise RuntimeError(f"Colab audit failed (rc={res.returncode}): {res.stderr or res.stdout}")
        txt = res.stdout
        bal_m = re.search(r"Current balance:\s*([0-9.]+)", txt)
        rate_m = re.search(r"Usage rate:\s*([0-9.]+)", txt)
        act_m = re.search(r"Active assignments:\s*(\d+)", txt)
        balance = float(bal_m.group(1)) if bal_m else 0.0
        rate = float(rate_m.group(1)) if rate_m else 0.0
        active_n = int(act_m.group(1)) if act_m else 0

        sessions: list[ColabSessionInfo] = []
        sess_part = txt.split("===SESSIONS===", 1)[1] if "===SESSIONS===" in txt else ""
        for line in sess_part.splitlines():
            line_s = line.strip()
            if not line_s or line_s.startswith(("Current ", "Usage ", "Active ", "No active ")):
                continue
            # Format: [?] <name> | Hardware: L4 | Shape: Standard | Variant: GPU
            m = re.search(r"\]\s+(\S+)\s+\|\s+Hardware:\s*([^|]+)\|\s+Shape:\s*([^|]+)\|\s+Variant:\s*(\S+)", line_s)
            if m:
                sname = m.group(1).strip()
                hw = m.group(2).strip()
                shape = m.group(3).strip()
                var = m.group(4).strip()
                sessions.append(
                    ColabSessionInfo(
                        name=sname,
                        hardware=hw,
                        shape=shape,
                        variant=var,
                        is_rua_owned=sname.startswith("rua-"),
                        raw_line=line_s,
                    )
                )

        foreign_high = sum(
            1 for s in sessions if (not s.is_rua_owned) and (s.hardware.upper() in HIGH_DEMAND_GPUS)
        )
        rua_owned = tuple(s for s in sessions if s.is_rua_owned)
        return ColabUsageReport(
            balance_cu=balance,
            usage_rate_per_hr=rate,
            active_assignments=active_n,
            sessions=tuple(sessions),
            foreign_high_gpu_count=foreign_high,
            rua_sessions=rua_owned,
        )

    def recommend_tier_plan(self, report: ColabUsageReport, *, tier: str = "heavy") -> list[tuple[str, bool]]:
        if tier == "throughput":
            return list(THROUGHPUT_WATERFALL)
        # If foreign (e.g. Goose) high-demand GPU is already active, still probe G4/H100 once
        # only if foreign_high_gpu_count == 0, else go straight to L4 to avoid 412 contention.
        if report.foreign_high_gpu_count >= 1:
            return [("L4", False), ("T4", False)]
        return list(HEAVY_WATERFALL)

    def provision(
        self,
        *,
        role: str,
        tier: str = "heavy",
        reuse_existing: bool = True,
    ) -> tuple[str, str]:
        """Allocate or reuse a ``rua-*`` session. Returns ``(session_name, gpu_hw)``."""
        rep = self.audit()
        safe_role = re.sub(r"[^a-zA-Z0-9_-]", "-", role.lower()).strip("-") or "worker"
        if reuse_existing:
            for s in rep.rua_sessions:
                if s.name.startswith(f"rua-{safe_role}-"):
                    return s.name, s.hardware

        plan = self.recommend_tier_plan(rep, tier=tier)
        errors: list[str] = []
        for gpu, high_mem in plan:
            sname = self.validate_rua_session_name(f"rua-{safe_role}-{gpu.lower()}")
            hm_flag = " --high-mem" if high_mem else ""
            cmd = self._colab_cmd(f"new -s {shlex.quote(sname)} --gpu {gpu}{hm_flag}", fast_fail=True)
            res = _run_wsl_bash(cmd, timeout_s=45.0)
            if res.returncode == 0:
                return sname, gpu
            err_msg = (res.stderr or res.stdout).strip().splitlines()[-1:] or ["unknown"]
            errors.append(f"{gpu}: {err_msg[0]}")
            # Verify no orphan session spawned on fast-fail timeout/503/412
            post = self.audit()
            for s in post.rua_sessions:
                if s.name == sname:
                    return s.name, s.hardware
            if "401" in res.stdout + res.stderr or "403" in res.stdout + res.stderr:
                raise RuntimeError(f"Colab auth error (401/403); re-authorize interactively: {res.stderr}")
        raise RuntimeError(f"All Colab GPU candidates failed for tier={tier}: " + " ; ".join(errors))

    def ssh_exec(self, session_name: str, remote_bash: str, *, timeout_s: float = 300.0) -> subprocess.CompletedProcess[str]:
        sname = self.validate_rua_session_name(session_name)
        cmd = self._colab_cmd(f"ssh -s {shlex.quote(sname)} -- {shlex.quote(remote_bash)} </dev/null")
        return _run_wsl_bash(cmd, timeout_s=timeout_s)

    def rsync_to_session(
        self,
        session_name: str,
        local_dir: Path | str,
        remote_dir: str,
        *,
        excludes: tuple[str, ...] = (".git", "__pycache__", ".pytest_cache", "target", "artifacts"),
        timeout_s: float = 180.0,
    ) -> None:
        sname = self.validate_rua_session_name(session_name)
        src = win_to_wsl_path(local_dir).rstrip("/") + "/"
        ex_flags = " ".join(f"--exclude={shlex.quote(e)}" for e in excludes)
        ssh_cmd = f"{COLAB_EXEC} --config {shlex.quote(self.config_path)} ssh -s {shlex.quote(sname)} --"
        # First ensure remote directory exists
        mk = self.ssh_exec(sname, f"mkdir -p {shlex.quote(remote_dir)}", timeout_s=30.0)
        if mk.returncode != 0:
            raise RuntimeError(f"Failed to mkdir {remote_dir} on {sname}: {mk.stderr or mk.stdout}")
        # Pack via tar over ssh (works universally with colab-proxy-exec ssh -s <name> without extra ssh aliases)
        ex_tar = " ".join(f"--exclude={shlex.quote(e)}" for e in excludes)
        cmd = (
            f"tar -C {shlex.quote(src)} {ex_tar} -czf - . | "
            f"{ssh_cmd} {shlex.quote(f'tar -C {shlex.quote(remote_dir)} -xzf -')}"
        )
        res = _run_wsl_bash(cmd, timeout_s=timeout_s)
        if res.returncode != 0:
            raise RuntimeError(f"Sync to {sname}:{remote_dir} failed (rc={res.returncode}): {res.stderr or res.stdout}")

    def pull_from_session(
        self,
        session_name: str,
        remote_dir: str,
        local_dir: Path | str,
        *,
        timeout_s: float = 180.0,
    ) -> None:
        sname = self.validate_rua_session_name(session_name)
        dst_wsl = win_to_wsl_path(local_dir)
        ssh_cmd = f"{COLAB_EXEC} --config {shlex.quote(self.config_path)} ssh -s {shlex.quote(sname)} --"
        cmd = (
            f"mkdir -p {shlex.quote(dst_wsl)} && "
            f"{ssh_cmd} {shlex.quote(f'tar -C {shlex.quote(remote_dir)} -czf - .')} | "
            f"tar -C {shlex.quote(dst_wsl)} -xzf -"
        )
        res = _run_wsl_bash(cmd, timeout_s=timeout_s)
        if res.returncode != 0:
            raise RuntimeError(f"Pull from {sname}:{remote_dir} failed (rc={res.returncode}): {res.stderr or res.stdout}")

    def stop_session(self, session_name: str) -> None:
        sname = self.validate_rua_session_name(session_name)
        res = _run_wsl_bash(self._colab_cmd(f"stop -s {shlex.quote(sname)}"), timeout_s=45.0)
        if res.returncode != 0:
            raise RuntimeError(f"Failed stopping {sname}: {res.stderr or res.stdout}")

    def stop_all_rua_sessions(self) -> list[str]:
        """Stop ONLY ``rua-*`` sessions; strictly leaves all Goose / user sessions untouched."""
        rep = self.audit()
        stopped: list[str] = []
        for s in rep.rua_sessions:
            self.stop_session(s.name)
            stopped.append(s.name)
        return stopped


def main() -> None:
    parser = argparse.ArgumentParser(description="RUA Infra Colab Slot Coordinator")
    parser.add_argument("--dry-run-audit", action="store_true", help="Read-only audit of Colab quota and active sessions")
    parser.add_argument("--tier", choices=("heavy", "throughput"), default="heavy")
    parser.add_argument("--stop-rua", action="store_true", help="Stop only rua-* sessions")
    args = parser.parse_args()

    coord = ColabSlotCoordinator(job_tag="audit")
    if args.stop_rua:
        stopped = coord.stop_all_rua_sessions()
        print(json.dumps({"stopped_rua_sessions": stopped}, indent=2))
        return

    rep = coord.audit()
    out = rep.to_dict()
    out["recommended_plan"] = [
        {"gpu": g, "high_mem": hm} for g, hm in coord.recommend_tier_plan(rep, tier=args.tier)
    ]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
