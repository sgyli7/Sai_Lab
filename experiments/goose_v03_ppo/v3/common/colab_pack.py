"""Single-VM multi-job Colab GPU packer for concurrent Goose V3 PPO training and evaluation."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shlex
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence

from ...v2.colab.launcher import (
    REMOTE_PYTHON,
    REMOTE_ROOT,
    ColabSession,
    bootstrap_remote_venv,
    colab_sessions,
    colab_usage,
    sync_payload,
)
from .colab_runner import (
    ensure_remote_media_deps,
    repo_root,
    rsync_from_remote,
    run_ssh_retry,
    wait_for_colab_slot,
)

DEFAULT_TIERS: tuple[str, ...] = ("G4", "H100", "A100", "L4", "T4")
DEFAULT_REMOTE_IN_ROOT = "/content/v3_in"
DEFAULT_REMOTE_OUT_ROOT = "/content/v3_out"
DEFAULT_REMOTE_CACHE_ROOT = "/content/v3_pack_cache"
DEFAULT_EXCLUDES_DOWNLOAD: tuple[str, ...] = (
    "__pycache__",
    "*.pyc",
    "actor_[0-9]*.onnx",
    "policy_v3_[0-9]*.json",
)
DEFAULT_VRAM_RESERVE_GB = 2.0
DEFAULT_LIVE_VRAM_HEADROOM_GB = 1.5
DEFAULT_RAM_RESERVE_GB = 2.0
DEFAULT_MIN_JOB_VRAM_GB = 2.8
DEFAULT_MIN_JOB_RAM_GB = 2.5
DEFAULT_LAUNCH_STAGGER_S = 15.0

_JOB_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_WORKER_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
_WIN_DRIVE_RE = re.compile(r"^([a-zA-Z]):[\\/](.*)$")
_WSL_MNT_RE = re.compile(r"^/mnt/([a-zA-Z])/(.*)$")

# Empirical + conservative OOM-safe VRAM & host-RAM budgets per V3 task process.
# Calibrated against live Colab T4 nvidia-smi telemetry from pickup_v3_s5 (#232: 1536 envs,
# h=48, 6 subworlds, nconmax=80, njmax=384 -> 1843 / 15360 MiB = 1.80 GiB at 60% GPU util),
# plus safety headroom for 2x symmetry PPO peak, Warp mempool spikes, and EGL rendering.
V3_TASK_VRAM_PROFILES: dict[str, dict[str, Any]] = {
    "standup_v3_2048": {
        "task": "standup_v3",
        "num_envs": 2048,
        "nconmax": 56,
        "njmax": 256,
        "subworlds": 2,
        "est_vram_gb": 1.8,
        "safe_min_gpu_mem_gb": 2.5,
        "safe_min_ram_gb": 2.5,
        "t4_policy_sps": 12600,
    },
    "standup_v3_3072": {
        "task": "standup_v3",
        "num_envs": 3072,
        "nconmax": 56,
        "njmax": 256,
        "subworlds": 2,
        "est_vram_gb": 2.3,
        "safe_min_gpu_mem_gb": 3.2,
        "safe_min_ram_gb": 3.0,
        "t4_policy_sps": None,
    },
    "standup_v3_4096": {
        "task": "standup_v3",
        "num_envs": 4096,
        "nconmax": 56,
        "njmax": 256,
        "subworlds": 2,
        "est_vram_gb": 2.9,
        "safe_min_gpu_mem_gb": 4.0,
        "safe_min_ram_gb": 3.5,
        "t4_policy_sps": None,
    },
    "locomotion_v3_2048": {
        "task": "locomotion_v3",
        "num_envs": 2048,
        "nconmax": 64,
        "njmax": 320,
        "subworlds": 2,
        "est_vram_gb": 2.0,
        "safe_min_gpu_mem_gb": 2.8,
        "safe_min_ram_gb": 2.5,
        "t4_policy_sps": 12100,
    },
    "locomotion_v3_3072": {
        "task": "locomotion_v3",
        "num_envs": 3072,
        "nconmax": 64,
        "njmax": 320,
        "subworlds": 2,
        "est_vram_gb": 2.6,
        "safe_min_gpu_mem_gb": 3.6,
        "safe_min_ram_gb": 3.0,
        "t4_policy_sps": None,
    },
    "locomotion_v3_4096": {
        "task": "locomotion_v3",
        "num_envs": 4096,
        "nconmax": 64,
        "njmax": 320,
        "subworlds": 2,
        "est_vram_gb": 3.2,
        "safe_min_gpu_mem_gb": 4.5,
        "safe_min_ram_gb": 3.5,
        "t4_policy_sps": None,
    },
    "pickup_v3_1536": {
        "task": "pickup_v3",
        "num_envs": 1536,
        "nconmax": 80,
        "njmax": 384,
        "subworlds": 6,
        "measured_vram_gb": 1.80,
        "est_vram_gb": 1.8,
        "safe_min_gpu_mem_gb": 2.5,
        "safe_min_ram_gb": 2.8,
        "t4_policy_sps": 8642,
        "t4_gpu_util_pct": 60,
    },
    "pickup_v3_2048": {
        "task": "pickup_v3",
        "num_envs": 2048,
        "nconmax": 80,
        "njmax": 384,
        "subworlds": 6,
        "est_vram_gb": 2.2,
        "safe_min_gpu_mem_gb": 3.0,
        "safe_min_ram_gb": 3.0,
        "t4_policy_sps": None,
    },
    "pickup_v3_3072": {
        "task": "pickup_v3",
        "num_envs": 3072,
        "nconmax": 80,
        "njmax": 384,
        "subworlds": 6,
        "est_vram_gb": 3.1,
        "safe_min_gpu_mem_gb": 4.2,
        "safe_min_ram_gb": 3.8,
        "t4_policy_sps": None,
    },
}

TIER_HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "T4": {
        "gpu_name": "Tesla T4",
        "vram_gb": 15.0,
        "vcpus": 2,
        "ram_gb": 12.7,
        "cu_per_hr_est": 1.32,
        "recommended_max_2048": 2,
        "recommended_max_3072": 2,
        "notes": "Single pickup_v3 uses only 1.80/15 GiB VRAM (60% util); 2 concurrent jobs push util ~95%+ safely (cap=2 due to 2 vCPUs & 12.7 GiB RAM).",
    },
    "L4": {
        "gpu_name": "NVIDIA L4",
        "vram_gb": 22.5,
        "vcpus": 12,
        "ram_gb": 53.0,
        "cu_per_hr_est": 1.9,
        "recommended_max_2048": 6,
        "recommended_max_3072": 4,
        "notes": "Easily runs all 3 V3 skills (standup+loco+pickup) concurrently at 2048 or 3072 envs (~6-9 GiB / 22.5 GiB).",
    },
    "A100_40": {
        "gpu_name": "NVIDIA A100-SXM4-40GB",
        "vram_gb": 39.6,
        "vcpus": 12,
        "ram_gb": 83.5,
        "cu_per_hr_est": 6.7,
        "recommended_max_2048": 8,
        "recommended_max_3072": 6,
        "notes": "VRAM fits 9-12 jobs; recommend 6-8 concurrent to match 12 vCPUs cleanly.",
    },
    "A100_80": {
        "gpu_name": "NVIDIA A100-SXM4-80GB",
        "vram_gb": 79.2,
        "vcpus": 12,
        "ram_gb": 167.0,
        "cu_per_hr_est": 8.9,
        "recommended_max_2048": 10,
        "recommended_max_3072": 8,
        "notes": "VRAM fits 18+ jobs; compute/CPU sweet spot is 8-10 concurrent jobs on 12 vCPUs.",
    },
    "H100": {
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "vram_gb": 79.2,
        "vcpus": 26,
        "ram_gb": 167.0,
        "cu_per_hr_est": 13.0,
        "recommended_max_2048": 12,
        "recommended_max_3072": 10,
        "notes": "Highest SM + HBM3 bandwidth + 26 vCPUs; 8-12 concurrent jobs saturate cleanly.",
    },
    "G4": {
        "gpu_name": "RTX PRO 6000 Blackwell (96 GB)",
        "vram_gb": 95.0,
        "vcpus": 16,
        "ram_gb": 177.0,
        "cu_per_hr_est": 7.5,
        "recommended_max_2048": 12,
        "recommended_max_3072": 10,
        "notes": "Best VRAM/CU ratio for full V3 multi-skill + multi-seed sweeps (10-12 concurrent jobs).",
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_host_path(
    raw: str | Path,
    *,
    base_dir: Path | None = None,
    platform_name: str | None = None,
) -> Path:
    """Normalize local/manifest paths cleanly across Windows hosts and WSL2 mirrors.

    Converts Windows drive paths (``S:\\Works\\...``) to ``/mnt/s/Works/...`` on POSIX,
    and ``/mnt/s/Works/...`` to ``S:\\Works\\...`` on Windows. Relative paths resolve
    against ``base_dir`` (defaulting to ``repo_root()``).
    """
    plat = os.name if platform_name is None else platform_name
    text = str(raw).strip()
    if not text:
        raise ValueError("Path must be non-empty")

    if plat == "posix":
        m = _WIN_DRIVE_RE.match(text)
        if m:
            drive = m.group(1).lower()
            rest = m.group(2).replace("\\", "/").lstrip("/")
            return Path(f"/mnt/{drive}/{rest}")
        p = Path(text.replace("\\", "/"))
        if p.is_absolute():
            return p
        root = repo_root() if base_dir is None else Path(base_dir)
        return root / p

    # Windows host path handling
    m_wsl = _WSL_MNT_RE.match(text)
    if m_wsl:
        drive = m_wsl.group(1).upper()
        rest = m_wsl.group(2).replace("/", "\\")
        return Path(f"{drive}:\\{rest}")
    if _WIN_DRIVE_RE.match(text):
        return Path(PureWindowsPath(text))
    p = Path(text)
    if p.is_absolute():
        return p
    root = repo_root() if base_dir is None else Path(base_dir)
    return root / p


def resolve_mirror_output_dir(
    output_dir: Path,
    *,
    explicit_mirror: Path | None = None,
    mirror_root: Path | None = None,
    workspace_root: Path | None = None,
) -> Path | None:
    """Compute optional companion mirror output dir (e.g. WSL2 <-> Win11 /mnt/s mirror)."""
    if explicit_mirror is not None:
        return Path(explicit_mirror)
    if mirror_root is None:
        return None
    ws_root = (repo_root() if workspace_root is None else Path(workspace_root)).resolve()
    try:
        rel = output_dir.resolve().relative_to(ws_root)
    except ValueError:
        return None
    return Path(mirror_root) / rel


def mirror_directory(src_dir: Path, dst_dir: Path) -> int:
    """Mirror downloaded files from ``src_dir`` into ``dst_dir`` without deleting unrelated files."""
    src = Path(src_dir).resolve()
    dst = Path(dst_dir).resolve()
    if src == dst or not src.is_dir():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            st_src = item.stat()
            st_dst = target.stat()
            if st_src.st_size == st_dst.st_size and int(st_src.st_mtime) <= int(st_dst.st_mtime):
                continue
        tmp = target.with_name(f".{target.name}.packtmp")
        try:
            shutil.copy2(item, tmp)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        copied += 1
    return copied


def _validate_rel_input_name(name: str) -> str:
    cleaned = name.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or cleaned.startswith("~"):
        raise ValueError(f"local_inputs key must be a relative filename/path, got {name!r}")
    parts = PurePosixPath(cleaned).parts
    if any(part in ("..", ".", "") for part in parts):
        raise ValueError(f"local_inputs key contains unsafe path component: {name!r}")
    return "/".join(parts)


@dataclass(frozen=True)
class PackJob:
    """One independent GPU/eval job packed onto a shared Colab VM."""

    name: str
    output_dir: Path
    commands: tuple[str, ...]
    local_inputs: dict[str, Path] = field(default_factory=dict)
    min_gpu_mem_gb: float = DEFAULT_MIN_JOB_VRAM_GB
    t4_min_gpu_mem_gb: float | None = None
    min_ram_gb: float = DEFAULT_MIN_JOB_RAM_GB
    eval_cmd: str | None = None
    mirror_output_dir: Path | None = None

    def __post_init__(self) -> None:
        if not _JOB_NAME_RE.fullmatch(self.name):
            raise ValueError(f"Invalid job name {self.name!r}; must match {_JOB_NAME_RE.pattern}")
        if not self.commands or any(not str(c).strip() for c in self.commands):
            raise ValueError(f"Job {self.name!r} must provide at least one non-empty command")
        if not math.isfinite(self.min_gpu_mem_gb) or self.min_gpu_mem_gb <= 0.0:
            raise ValueError(f"Job {self.name!r} min_gpu_mem_gb must be positive finite, got {self.min_gpu_mem_gb}")
        if self.t4_min_gpu_mem_gb is not None and (
            not math.isfinite(self.t4_min_gpu_mem_gb) or self.t4_min_gpu_mem_gb <= 0.0
        ):
            raise ValueError(
                f"Job {self.name!r} t4_min_gpu_mem_gb must be positive finite, got {self.t4_min_gpu_mem_gb}"
            )
        if not math.isfinite(self.min_ram_gb) or self.min_ram_gb < 0.0:
            raise ValueError(f"Job {self.name!r} min_ram_gb must be non-negative finite, got {self.min_ram_gb}")
        for key in self.local_inputs:
            _validate_rel_input_name(key)

    def effective_vram_gb(self, active_tier: str | None = None) -> float:
        if active_tier == "T4" and self.t4_min_gpu_mem_gb is not None:
            return float(self.t4_min_gpu_mem_gb)
        return float(self.min_gpu_mem_gb)


@dataclass(frozen=True)
class PackManifest:
    """Validated multi-job Colab packing manifest."""

    jobs: tuple[PackJob, ...]
    worker: str = "v3_pack"
    tiers: tuple[str, ...] = DEFAULT_TIERS
    max_concurrent: int | None = None
    high_mem: bool = False
    enable_egl: bool = True
    max_runtime_s: float = 7200.0
    poll_s: float = 30.0
    assign_timeout_s: float = 60.0
    vram_reserve_gb: float = DEFAULT_VRAM_RESERVE_GB
    live_vram_headroom_gb: float = DEFAULT_LIVE_VRAM_HEADROOM_GB
    ram_reserve_gb: float = DEFAULT_RAM_RESERVE_GB
    launch_stagger_s: float = DEFAULT_LAUNCH_STAGGER_S
    strict_vram: bool = False
    download_checkpoints: bool = True
    excludes_download: tuple[str, ...] = DEFAULT_EXCLUDES_DOWNLOAD
    mirror_root: Path | None = None

    def __post_init__(self) -> None:
        if not self.jobs:
            raise ValueError("PackManifest requires at least one job")
        seen: set[str] = set()
        for job in self.jobs:
            if job.name in seen:
                raise ValueError(f"Duplicate job name in manifest: {job.name!r}")
            seen.add(job.name)
        if not _WORKER_NAME_RE.fullmatch(self.worker):
            raise ValueError(f"Invalid worker name {self.worker!r}")
        if not self.tiers:
            raise ValueError("tiers must be non-empty")
        if self.max_concurrent is not None and int(self.max_concurrent) < 1:
            raise ValueError("max_concurrent must be >= 1 when specified")
        if self.max_runtime_s <= 0.0 or self.poll_s <= 0.0 or self.assign_timeout_s <= 0.0:
            raise ValueError("max_runtime_s, poll_s, and assign_timeout_s must be positive")
        if self.vram_reserve_gb < 0.0 or self.live_vram_headroom_gb < 0.0 or self.ram_reserve_gb < 0.0:
            raise ValueError("vram_reserve_gb, live_vram_headroom_gb, and ram_reserve_gb must be >= 0")
        if self.launch_stagger_s < 0.0:
            raise ValueError("launch_stagger_s must be >= 0")


def _parse_commands(raw: Any, job_name: str) -> tuple[str, ...]:
    if isinstance(raw, str):
        lines = [raw.strip()] if raw.strip() else []
    elif isinstance(raw, Sequence):
        lines = [str(item).strip() for item in raw if str(item).strip()]
    else:
        raise ValueError(f"Job {job_name!r} commands must be a string or list of strings")
    if not lines:
        raise ValueError(f"Job {job_name!r} has empty commands")
    return tuple(lines)


def _parse_eval_cmd(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        return s or None
    if isinstance(raw, Sequence):
        parts = [str(item).strip() for item in raw if str(item).strip()]
        return "\n".join(parts) if parts else None
    raise ValueError(f"eval_cmd must be a string, list of strings, or null, got {type(raw).__name__}")


def parse_pack_manifest(
    data: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    workspace_root: Path | None = None,
    platform_name: str | None = None,
) -> PackManifest:
    """Parse a JSON dict or job-list manifest into a validated ``PackManifest``."""
    ws_root = repo_root() if workspace_root is None else Path(workspace_root)
    if isinstance(data, Mapping):
        raw_jobs = data.get("jobs")
        if not isinstance(raw_jobs, Sequence) or isinstance(raw_jobs, (str, bytes)):
            raise ValueError("Manifest dict must contain a 'jobs' list")
        top = data
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        raw_jobs = data
        top = {}
    else:
        raise ValueError("Manifest JSON must be an object with 'jobs' or a list of job objects")

    jobs: list[PackJob] = []
    for idx, entry in enumerate(raw_jobs):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest job #{idx} must be an object")
        name = str(entry.get("name", "")).strip()
        if not name:
            raise ValueError(f"Manifest job #{idx} missing 'name'")
        if "output_dir" not in entry or not str(entry["output_dir"]).strip():
            raise ValueError(f"Job {name!r} missing 'output_dir'")
        out_dir = normalize_host_path(entry["output_dir"], base_dir=ws_root, platform_name=platform_name)

        raw_inputs = entry.get("local_inputs") or {}
        if not isinstance(raw_inputs, Mapping):
            raise ValueError(f"Job {name!r} local_inputs must be an object mapping remote_name -> local_path")
        local_inputs: dict[str, Path] = {}
        for k, v in raw_inputs.items():
            rel_key = _validate_rel_input_name(str(k))
            local_inputs[rel_key] = normalize_host_path(v, base_dir=ws_root, platform_name=platform_name)

        mirror_out = None
        if entry.get("mirror_output_dir"):
            mirror_out = normalize_host_path(
                entry["mirror_output_dir"], base_dir=ws_root, platform_name=platform_name
            )

        jobs.append(
            PackJob(
                name=name,
                output_dir=out_dir,
                commands=_parse_commands(entry.get("commands"), name),
                local_inputs=local_inputs,
                min_gpu_mem_gb=float(entry.get("min_gpu_mem_gb", DEFAULT_MIN_JOB_VRAM_GB)),
                t4_min_gpu_mem_gb=(
                    float(entry["t4_min_gpu_mem_gb"])
                    if entry.get("t4_min_gpu_mem_gb") is not None
                    else None
                ),
                min_ram_gb=float(entry.get("min_ram_gb", DEFAULT_MIN_JOB_RAM_GB)),
                eval_cmd=_parse_eval_cmd(entry.get("eval_cmd")),
                mirror_output_dir=mirror_out,
            )
        )

    mirror_root = None
    if top.get("mirror_root"):
        mirror_root = normalize_host_path(top["mirror_root"], base_dir=ws_root, platform_name=platform_name)

    tiers_raw = top.get("tiers")
    tiers = tuple(str(t) for t in tiers_raw) if tiers_raw else DEFAULT_TIERS
    excludes_raw = top.get("excludes_download")
    excludes = tuple(str(p) for p in excludes_raw) if excludes_raw is not None else DEFAULT_EXCLUDES_DOWNLOAD

    return PackManifest(
        jobs=tuple(jobs),
        worker=str(top.get("worker", "v3_pack")),
        tiers=tiers,
        max_concurrent=int(top["max_concurrent"]) if top.get("max_concurrent") is not None else None,
        high_mem=bool(top.get("high_mem", False)),
        enable_egl=bool(top.get("enable_egl", True)),
        max_runtime_s=float(top.get("max_runtime_s", 7200.0)),
        poll_s=float(top.get("poll_s", 30.0)),
        assign_timeout_s=float(top.get("assign_timeout_s", 60.0)),
        vram_reserve_gb=float(top.get("vram_reserve_gb", DEFAULT_VRAM_RESERVE_GB)),
        live_vram_headroom_gb=float(top.get("live_vram_headroom_gb", DEFAULT_LIVE_VRAM_HEADROOM_GB)),
        ram_reserve_gb=float(top.get("ram_reserve_gb", DEFAULT_RAM_RESERVE_GB)),
        launch_stagger_s=float(top.get("launch_stagger_s", DEFAULT_LAUNCH_STAGGER_S)),
        strict_vram=bool(top.get("strict_vram", False)),
        download_checkpoints=bool(top.get("download_checkpoints", True)),
        excludes_download=excludes,
        mirror_root=mirror_root,
    )


def load_pack_manifest(
    path: Path | str,
    *,
    workspace_root: Path | None = None,
    platform_name: str | None = None,
) -> PackManifest:
    """Load and validate a JSON packing manifest file."""
    manifest_path = Path(path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return parse_pack_manifest(raw, workspace_root=workspace_root, platform_name=platform_name)


@dataclass(frozen=True)
class GpuTelemetry:
    """Live GPU utilization, VRAM, and optional host RAM sample."""

    timestamp_utc: str
    gpu_name: str
    util_pct: float
    mem_used_mb: float
    mem_free_mb: float
    mem_total_mb: float
    temp_c: float | None = None
    power_w: float | None = None
    ram_avail_mb: float | None = None

    @property
    def mem_total_gb(self) -> float:
        return self.mem_total_mb / 1024.0

    @property
    def mem_used_gb(self) -> float:
        return self.mem_used_mb / 1024.0

    @property
    def mem_free_gb(self) -> float:
        return self.mem_free_mb / 1024.0

    @property
    def ram_avail_gb(self) -> float | None:
        return None if self.ram_avail_mb is None else self.ram_avail_mb / 1024.0


@dataclass(frozen=True)
class VmHardwareInfo:
    """Initial hardware inventory of the allocated Colab VM."""

    gpu_name: str
    gpu_mem_total_mb: float
    gpu_mem_free_mb: float
    gpu_mem_used_mb: float
    cpu_count: int
    ram_total_mb: float
    ram_avail_mb: float

    @property
    def gpu_mem_total_gb(self) -> float:
        return self.gpu_mem_total_mb / 1024.0

    @property
    def gpu_mem_free_gb(self) -> float:
        return self.gpu_mem_free_mb / 1024.0

    @property
    def ram_total_gb(self) -> float:
        return self.ram_total_mb / 1024.0

    @property
    def ram_avail_gb(self) -> float:
        return self.ram_avail_mb / 1024.0


def _parse_optional_float(token: str) -> float | None:
    s = token.strip()
    if not s or s.lower() in ("n/a", "[n/a]", "[not supported]", "nan"):
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_nvidia_smi_csv(
    line: str,
    *,
    ram_avail_mb: float | None = None,
    timestamp_utc: str | None = None,
) -> GpuTelemetry | None:
    """Parse ``nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu,power.draw``."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 5:
        return None
    util = _parse_optional_float(parts[1])
    used = _parse_optional_float(parts[2])
    free = _parse_optional_float(parts[3])
    total = _parse_optional_float(parts[4])
    if util is None or used is None or free is None or total is None or total <= 0.0:
        return None
    temp = _parse_optional_float(parts[5]) if len(parts) > 5 else None
    power = _parse_optional_float(parts[6]) if len(parts) > 6 else None
    return GpuTelemetry(
        timestamp_utc=timestamp_utc or _utc_now(),
        gpu_name=parts[0],
        util_pct=util,
        mem_used_mb=used,
        mem_free_mb=free,
        mem_total_mb=total,
        temp_c=temp,
        power_w=power,
        ram_avail_mb=ram_avail_mb,
    )


def parse_vm_hardware_probe(stdout: str) -> VmHardwareInfo:
    """Parse combined GPU + nproc + free -m probe output from remote VM."""
    gpu_name = "unknown"
    total_mb = 0.0
    free_mb = 0.0
    used_mb = 0.0
    cpu_count = 2
    ram_total_mb = 12288.0
    ram_avail_mb = 10240.0

    for raw in stdout.splitlines():
        line = raw.strip()
        if line.startswith("__HW_GPU__ "):
            payload = line[len("__HW_GPU__ ") :].strip()
            parts = [p.strip() for p in payload.split(",")]
            if len(parts) >= 4:
                gpu_name = parts[0]
                t_val = _parse_optional_float(parts[1])
                f_val = _parse_optional_float(parts[2])
                u_val = _parse_optional_float(parts[3])
                if t_val is not None:
                    total_mb = t_val
                if f_val is not None:
                    free_mb = f_val
                if u_val is not None:
                    used_mb = u_val
        elif line.startswith("__HW_CPU__ "):
            try:
                cpu_count = max(1, int(line.split()[1]))
            except (IndexError, ValueError):
                pass
        elif line.startswith("__HW_RAM__ "):
            toks = line.split()
            if len(toks) >= 3:
                t_ram = _parse_optional_float(toks[1])
                a_ram = _parse_optional_float(toks[2])
                if t_ram is not None and t_ram > 0.0:
                    ram_total_mb = t_ram
                if a_ram is not None and a_ram >= 0.0:
                    ram_avail_mb = a_ram

    if total_mb <= 0.0:
        raise RuntimeError(f"Failed to detect GPU memory from remote hardware probe:\n{stdout}")
    if free_mb <= 0.0 and total_mb > used_mb:
        free_mb = total_mb - used_mb
    return VmHardwareInfo(
        gpu_name=gpu_name,
        gpu_mem_total_mb=total_mb,
        gpu_mem_free_mb=free_mb,
        gpu_mem_used_mb=used_mb,
        cpu_count=cpu_count,
        ram_total_mb=ram_total_mb,
        ram_avail_mb=ram_avail_mb,
    )


def probe_vm_hardware(sess: ColabSession) -> VmHardwareInfo:
    """Query GPU model/VRAM, vCPU count, and host RAM once on the allocated Colab VM."""
    script = "\n".join(
        (
            "gpu=$(nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used --format=csv,noheader,nounits | head -n 1)",
            'echo "__HW_GPU__ $gpu"',
            'echo "__HW_CPU__ $(nproc || echo 2)"',
            'ram=$(free -m | awk \'/^Mem:/ {print $2, $7}\')',
            'echo "__HW_RAM__ $ram"',
        )
    )
    proc = run_ssh_retry(sess, f"bash -lc {shlex.quote(script)}", timeout=60.0)
    return parse_vm_hardware_probe(proc.stdout)


def estimate_max_concurrent(
    gpu_mem_gb: float,
    min_job_vram_gb: float,
    *,
    vram_reserve_gb: float = DEFAULT_VRAM_RESERVE_GB,
    cpu_count: int | None = None,
    ram_total_gb: float | None = None,
    min_job_ram_gb: float = DEFAULT_MIN_JOB_RAM_GB,
    ram_reserve_gb: float = DEFAULT_RAM_RESERVE_GB,
    max_concurrent: int | None = None,
) -> int:
    """Compute OOM-safe concurrency cap from GPU VRAM, host RAM, vCPU count, and optional override."""
    if gpu_mem_gb <= 0.0 or min_job_vram_gb <= 0.0:
        return 1
    usable_vram = max(0.0, float(gpu_mem_gb) - float(vram_reserve_gb))
    vram_cap = max(1, int(math.floor((usable_vram + 1e-6) / float(min_job_vram_gb))))

    cap = vram_cap
    if ram_total_gb is not None and min_job_ram_gb > 0.0:
        usable_ram = max(0.0, float(ram_total_gb) - float(ram_reserve_gb))
        ram_cap = max(1, int(math.floor((usable_ram + 1e-6) / float(min_job_ram_gb))))
        cap = min(cap, ram_cap)
    if cpu_count is not None and cpu_count > 0:
        # Each GPU PPO process needs ~1 host CPU thread for rollout/env control + Warp launch.
        cpu_cap = max(1, int(cpu_count))
        cap = min(cap, cpu_cap)
    if max_concurrent is not None:
        cap = min(cap, max(1, int(max_concurrent)))
    return max(1, cap)


def recommend_packing_capacity(
    gpu_mem_gb: float,
    *,
    cpu_count: int | None = None,
    ram_total_gb: float | None = None,
    vram_reserve_gb: float = DEFAULT_VRAM_RESERVE_GB,
) -> dict[str, Any]:
    """Return recommended max concurrent V3 jobs for a given GPU VRAM / host profile."""
    per_profile: dict[str, int] = {}
    for key, prof in V3_TASK_VRAM_PROFILES.items():
        per_profile[key] = estimate_max_concurrent(
            gpu_mem_gb,
            float(prof["safe_min_gpu_mem_gb"]),
            vram_reserve_gb=vram_reserve_gb,
            cpu_count=cpu_count,
            ram_total_gb=ram_total_gb,
            min_job_ram_gb=float(prof["safe_min_ram_gb"]),
        )
    return {
        "gpu_mem_gb": round(float(gpu_mem_gb), 2),
        "vram_reserve_gb": round(float(vram_reserve_gb), 2),
        "usable_vram_gb": round(max(0.0, float(gpu_mem_gb) - float(vram_reserve_gb)), 2),
        "cpu_count": cpu_count,
        "ram_total_gb": ram_total_gb,
        "max_concurrent_by_profile": per_profile,
    }


@dataclass
class RunningJobState:
    """Mutable runtime state for one active remote job."""

    job: PackJob
    slot: int
    remote_out: str
    remote_in: str
    booked_vram_gb: float
    booked_ram_gb: float
    started_at: float
    pid: int = 0
    last_log_line: int = 1
    remote_rc: int | None = None


class PackScheduler:
    """Deterministic VRAM + host-RAM aware concurrency scheduler for a single GPU VM."""

    def __init__(
        self,
        manifest: PackManifest,
        hw: VmHardwareInfo,
        *,
        active_tier: str | None = None,
    ) -> None:
        self.manifest = manifest
        self.hw = hw
        self.active_tier = active_tier
        self.pending: list[PackJob] = list(manifest.jobs)
        self.running: dict[str, RunningJobState] = {}
        self.completed: dict[str, dict[str, Any]] = {}
        self.skipped: dict[str, dict[str, Any]] = {}
        self.last_launch_at: float | None = None

        min_vram = min(job.effective_vram_gb(active_tier) for job in manifest.jobs)
        min_ram = min(max(0.5, job.min_ram_gb) for job in manifest.jobs)
        self.effective_max_concurrent = estimate_max_concurrent(
            hw.gpu_mem_total_gb,
            min_vram,
            vram_reserve_gb=manifest.vram_reserve_gb,
            cpu_count=hw.cpu_count,
            ram_total_gb=hw.ram_total_gb,
            min_job_ram_gb=min_ram,
            ram_reserve_gb=manifest.ram_reserve_gb,
            max_concurrent=manifest.max_concurrent,
        )

    @property
    def usable_vram_gb(self) -> float:
        return max(0.0, self.hw.gpu_mem_total_gb - self.manifest.vram_reserve_gb)

    @property
    def usable_ram_gb(self) -> float:
        return max(0.0, self.hw.ram_total_gb - self.manifest.ram_reserve_gb)

    @property
    def booked_vram_gb(self) -> float:
        return sum(st.booked_vram_gb for st in self.running.values())

    @property
    def booked_ram_gb(self) -> float:
        return sum(st.booked_ram_gb for st in self.running.values())

    def has_work(self) -> bool:
        return bool(self.pending or self.running)

    def next_free_slot(self) -> int:
        used = {st.slot for st in self.running.values()}
        slot = 0
        while slot in used:
            slot += 1
        return slot

    def stagger_wait_s(self, now: float) -> float:
        if not self.running or self.last_launch_at is None or self.manifest.launch_stagger_s <= 0.0:
            return 0.0
        elapsed = now - self.last_launch_at
        return max(0.0, self.manifest.launch_stagger_s - elapsed)

    def can_admit(
        self,
        job: PackJob,
        *,
        live_telemetry: GpuTelemetry | None = None,
    ) -> tuple[bool, str]:
        if len(self.running) >= self.effective_max_concurrent:
            return False, "max_concurrent_reached"
        need_vram = job.effective_vram_gb(self.active_tier)
        need_ram = float(job.min_ram_gb)

        # Strict VRAM check rejects jobs that cannot fit even solo.
        if self.manifest.strict_vram and need_vram > self.usable_vram_gb + 1e-6:
            return False, f"strict_vram_exceeded({need_vram:.2f}GB>{self.usable_vram_gb:.2f}GB)"

        # If GPU is currently empty, allow 1 job to run solo (unless strict_vram rejected above).
        if not self.running:
            return True, "solo_admit"

        # Dual guard for concurrent packing:
        # 1) Declared booked budget prevents double-booking during Warp JIT warmup.
        if self.booked_vram_gb + need_vram > self.usable_vram_gb + 1e-6:
            return False, "booked_vram_full"
        if need_ram > 0.0 and self.booked_ram_gb + need_ram > self.usable_ram_gb + 1e-6:
            return False, "booked_ram_full"

        # 2) Live nvidia-smi & host RAM guard prevents launching when active jobs spike above estimate.
        if live_telemetry is not None:
            if live_telemetry.mem_free_gb < need_vram + self.manifest.live_vram_headroom_gb - 1e-6:
                return False, "live_vram_low"
            if (
                live_telemetry.ram_avail_gb is not None
                and need_ram > 0.0
                and live_telemetry.ram_avail_gb < need_ram + 1.0 - 1e-6
            ):
                return False, "live_ram_low"

        return True, "packed_admit"

    def select_launchable(
        self,
        *,
        now: float,
        live_telemetry: GpuTelemetry | None = None,
    ) -> list[PackJob]:
        """Select the next job(s) ready to launch right now, respecting stagger & VRAM guards."""
        if not self.pending:
            return []

        # Prune permanently unrunnable jobs under strict_vram=True first so queue never deadlocks.
        if self.manifest.strict_vram:
            kept: list[PackJob] = []
            for job in self.pending:
                need_vram = job.effective_vram_gb(self.active_tier)
                if need_vram > self.usable_vram_gb + 1e-6:
                    self.skipped[job.name] = {
                        "name": job.name,
                        "status": "skipped_vram",
                        "reason": (
                            f"min_gpu_mem_gb={need_vram:.2f} GB exceeds usable VRAM "
                            f"{self.usable_vram_gb:.2f} GB (total={self.hw.gpu_mem_total_gb:.2f} GB, "
                            f"reserve={self.manifest.vram_reserve_gb:.2f} GB)"
                        ),
                        "output_dir": str(job.output_dir),
                        "remote_rc": None,
                    }
                else:
                    kept.append(job)
            self.pending = kept

        if not self.pending:
            return []

        if self.stagger_wait_s(now) > 0.0:
            return []

        selected: list[PackJob] = []
        # When launch_stagger_s > 0, admit at most ONE job per tick so Warp JIT compiles don't collide.
        max_this_tick = 1 if self.manifest.launch_stagger_s > 0.0 else self.effective_max_concurrent

        idx = 0
        while idx < len(self.pending) and len(selected) < max_this_tick:
            cand = self.pending[idx]
            ok, _reason = self.can_admit(cand, live_telemetry=live_telemetry)
            if ok:
                selected.append(cand)
                self.pending.pop(idx)
                # Tentatively reserve slot/budget immediately so subsequent admissions in same tick account for it
                slot = self.next_free_slot()
                self.running[cand.name] = RunningJobState(
                    job=cand,
                    slot=slot,
                    remote_out=f"{DEFAULT_REMOTE_OUT_ROOT}/{cand.name}",
                    remote_in=f"{DEFAULT_REMOTE_IN_ROOT}/{cand.name}",
                    booked_vram_gb=cand.effective_vram_gb(self.active_tier),
                    booked_ram_gb=float(cand.min_ram_gb),
                    started_at=now,
                )
                self.last_launch_at = now
                if self.manifest.launch_stagger_s > 0.0:
                    break
            else:
                idx += 1
        return selected

    def mark_finished(self, name: str, result: dict[str, Any]) -> RunningJobState | None:
        st = self.running.pop(name, None)
        self.completed[name] = result
        return st


def build_job_run_script(
    job: PackJob,
    *,
    remote_pythonpath: str,
    active_tier: str | None,
    hw: VmHardwareInfo,
    slot: int,
    max_concurrent: int,
    enable_egl: bool,
    remote_in_root: str = DEFAULT_REMOTE_IN_ROOT,
    remote_out_root: str = DEFAULT_REMOTE_OUT_ROOT,
    remote_cache_root: str = DEFAULT_REMOTE_CACHE_ROOT,
) -> str:
    """Build isolated pure-LF bash wrapper for one packed job inside its own /content/v3_out/<job>/."""
    remote_out = f"{remote_out_root.rstrip('/')}/{job.name}"
    remote_in = f"{remote_in_root.rstrip('/')}/{job.name}"
    slot_cache = f"{remote_cache_root.rstrip('/')}/slot_{int(slot)}"
    eval_workers = max(1, hw.cpu_count // max(1, int(max_concurrent)))

    egl_lines = (
        "export __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/colab_nvidia_egl.json\n"
        "export MUJOCO_GL=egl\n"
        "export GOOSE_EVAL_KEEP_CUDA_FOR_EGL=1\n"
        if enable_egl
        else ""
    )
    cmd_block = "\n".join(job.commands)
    eval_block = ""
    if job.eval_cmd:
        eval_block = (
            'if [ "$TRAIN_RC" -eq 0 ]; then\n'
            f'  echo "[PACK-EVAL] starting eval_cmd for {job.name}" >> {shlex.quote(remote_out)}/stdout.log\n'
            "  (\n"
            "  set -e\n"
            f"  {job.eval_cmd}\n"
            f"  ) >> {shlex.quote(remote_out)}/stdout.log 2>&1\n"
            "  EVAL_RC=$?\n"
            f'  echo "$EVAL_RC" > {shlex.quote(remote_out)}/eval_rc.txt\n'
            '  FINAL_RC="$EVAL_RC"\n'
            "else\n"
            '  FINAL_RC="$TRAIN_RC"\n'
            "fi\n"
        )
    else:
        eval_block = 'FINAL_RC="$TRAIN_RC"\n'

    return (
        "#!/usr/bin/env bash\n"
        "set -uo pipefail\n"
        f"cd {shlex.quote(REMOTE_ROOT)}\n"
        "unset CUDA_VISIBLE_DEVICES\n"
        "export PYTHONDONTWRITEBYTECODE=1\n"
        "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2\n"
        f"export XDG_CACHE_HOME={shlex.quote(slot_cache)}\n"
        f"export WARP_CACHE_PATH={shlex.quote(slot_cache + '/warp')}\n"
        f"export PYTHONPATH={shlex.quote(remote_pythonpath)}\n"
        f"export V3_PYTHON={shlex.quote(REMOTE_PYTHON)}\n"
        f"export V3_OUT={shlex.quote(remote_out)}\n"
        f"export V3_IN={shlex.quote(remote_in)}\n"
        f"export V3_JOB_NAME={shlex.quote(job.name)}\n"
        f"export V3_ACTIVE_TIER={shlex.quote(str(active_tier or ''))}\n"
        f"export V3_GPU_MEM_GB={hw.gpu_mem_total_gb:.2f}\n"
        f"export V3_PACK_SLOT={int(slot)}\n"
        f"export V3_PACK_CONCURRENCY={int(max_concurrent)}\n"
        f"export V3_PACK_EVAL_WORKERS={int(eval_workers)}\n"
        f"{egl_lines}"
        f"mkdir -p {shlex.quote(remote_out)} {shlex.quote(remote_in)} {shlex.quote(slot_cache + '/warp')}\n"
        "(\n"
        "set -e\n"
        f"{cmd_block}\n"
        f") > {shlex.quote(remote_out)}/stdout.log 2>&1\n"
        "TRAIN_RC=$?\n"
        f'echo "$TRAIN_RC" > {shlex.quote(remote_out)}/train_rc.txt\n'
        f"{eval_block}"
        f'echo "$FINAL_RC" > {shlex.quote(remote_out)}/rc.txt.tmp\n'
        f"mv -f {shlex.quote(remote_out)}/rc.txt.tmp {shlex.quote(remote_out)}/rc.txt\n"
    )


def _stage_entry(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def stage_pack_inputs(jobs: Sequence[PackJob], stage_dir: Path) -> bool:
    """Validate and stage all per-job local_inputs under ``stage_dir/<job.name>/`` for one-shot rsync."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    has_any = False
    for job in jobs:
        for rel_name, src_path in job.local_inputs.items():
            src = Path(src_path)
            if not src.exists():
                raise FileNotFoundError(f"Missing local input for job {job.name!r} ({rel_name}): {src}")
            dst = stage_dir / job.name / rel_name
            _stage_entry(src, dst)
            has_any = True
    return has_any


def launch_remote_job(sess: ColabSession, st: RunningJobState, run_sh: str) -> int:
    """Upload ``run.sh`` and start one job detached on the remote Colab VM."""
    run_sh_b64 = base64.b64encode(run_sh.encode("utf-8")).decode("ascii")
    out = st.remote_out
    run_ssh_retry(
        sess,
        (
            f"mkdir -p {shlex.quote(out)} && "
            f"rm -f {shlex.quote(out)}/rc.txt {shlex.quote(out)}/rc.txt.tmp "
            f"{shlex.quote(out)}/train_rc.txt {shlex.quote(out)}/eval_rc.txt "
            f"{shlex.quote(out)}/train.pid {shlex.quote(out)}/stdout.log"
        ),
        timeout=60.0,
    )
    launch_py = (
        "import base64, pathlib, subprocess; "
        f"out = pathlib.Path({out!r}); "
        "pid_f = out / 'train.pid'; "
        "sh = out / 'run.sh'; "
        f"sh.write_bytes(base64.b64decode({run_sh_b64!r})); "
        "sh.chmod(0o755); "
        "p = subprocess.Popen(['bash', str(sh)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True); "
        "pid_f.write_text(str(p.pid) + chr(10)); "
        "print(p.pid)"
    )
    res = run_ssh_retry(sess, f"python3 -c {shlex.quote(launch_py)}", timeout=120.0)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    pid = int(lines[-1]) if lines and lines[-1].isdigit() else 0
    st.pid = pid
    return pid


def parse_batched_poll_output(stdout: str) -> tuple[GpuTelemetry | None, dict[str, dict[str, Any]]]:
    """Parse combined nvidia-smi + RAM + multi-job status/log output from one SSH poll."""
    smi_line: str | None = None
    ram_avail_mb: float | None = None
    jobs_out: dict[str, dict[str, Any]] = {}
    cur_job: str | None = None

    for raw in stdout.splitlines():
        if raw.startswith("__PACK_SMI__ "):
            smi_line = raw[len("__PACK_SMI__ ") :].strip()
            cur_job = None
        elif raw.startswith("__PACK_RAM__ "):
            toks = raw.split()
            if len(toks) >= 2:
                ram_avail_mb = _parse_optional_float(toks[1])
            cur_job = None
        elif raw.startswith("__PACK_JOB__ "):
            parts = raw.split()
            # __PACK_JOB__ <name> <alive> <total> [rc]
            if len(parts) >= 4:
                name = parts[1]
                alive = parts[2] == "1"
                total = int(parts[3]) if parts[3].isdigit() else 0
                rc_str = parts[4] if len(parts) > 4 else ""
                rc_val = int(rc_str) if rc_str.lstrip("-").isdigit() else None
                jobs_out[name] = {"alive": alive, "total_lines": total, "rc": rc_val, "lines": []}
                cur_job = name
        elif raw.startswith("__PACK_JOB_END__ "):
            cur_job = None
        elif cur_job is not None:
            jobs_out[cur_job]["lines"].append(raw)

    telemetry = parse_nvidia_smi_csv(smi_line, ram_avail_mb=ram_avail_mb) if smi_line else None
    return telemetry, jobs_out


def poll_remote_pack(
    sess: ColabSession,
    running: Mapping[str, RunningJobState],
) -> tuple[GpuTelemetry | None, dict[str, dict[str, Any]]]:
    """Poll live nvidia-smi GPU util/VRAM + all active jobs in ONE batched SSH invocation."""
    chunks = [
        'smi=$(nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)',
        'if [ -n "$smi" ]; then echo "__PACK_SMI__ $smi"; fi',
        'ram=$(free -m 2>/dev/null | awk \'/^Mem:/ {print $7}\' || true)',
        'if [ -n "$ram" ]; then echo "__PACK_RAM__ $ram"; fi',
    ]
    for name, st in running.items():
        q_out = shlex.quote(st.remote_out)
        last_line = max(1, int(st.last_log_line))
        chunks.append(
            f"pid=$(cat {q_out}/train.pid 2>/dev/null || echo 0); "
            f'alive=$(kill -0 "$pid" 2>/dev/null && echo 1 || echo 0); '
            f'rc=$(cat {q_out}/rc.txt 2>/dev/null || echo ""); '
            f"total=$(wc -l < {q_out}/stdout.log 2>/dev/null || echo 0); "
            f'echo "__PACK_JOB__ {name} $alive $total $rc"; '
            f'if [ "$total" -ge {last_line} ]; then sed -n "{last_line},\\$p" {q_out}/stdout.log; fi; '
            f'echo "__PACK_JOB_END__ {name}"'
        )
    script = "\n".join(chunks)
    proc = run_ssh_retry(sess, f"bash -lc {shlex.quote(script)}", timeout=120.0)
    return parse_batched_poll_output(proc.stdout)


def download_and_mirror_job(
    sess: ColabSession,
    job: PackJob,
    *,
    remote_out: str,
    excludes_download: Sequence[str],
    download_checkpoints: bool,
    mirror_root: Path | None,
    workspace_root: Path,
) -> dict[str, Any]:
    """Download one completed job's remote outputs to its own local output_dir + optional mirror."""
    out_dir = Path(job.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rsync_from_remote(
        sess,
        remote_out,
        out_dir,
        excludes=tuple(excludes_download) + ("*.pt",),
        timeout=420.0,
        retries=4,
    )
    print(f"[PACK-DOWNLOAD {job.name}] lightweight artifacts -> {out_dir}", flush=True)

    ckpt_ok = False
    ckpt_warn: str | None = None
    if download_checkpoints:
        try:
            rsync_from_remote(
                sess,
                remote_out,
                out_dir,
                includes=("*/", "*.pt"),
                excludes=("*",),
                timeout=900.0,
                retries=3,
            )
            ckpt_ok = True
            print(f"[PACK-DOWNLOAD {job.name}] checkpoints -> {out_dir}", flush=True)
        except Exception as exc:
            ckpt_warn = str(exc)
            print(f"[PACK-WARN {job.name}] checkpoint .pt download failed: {exc}", flush=True)

    mirror_dir = resolve_mirror_output_dir(
        out_dir,
        explicit_mirror=job.mirror_output_dir,
        mirror_root=mirror_root,
        workspace_root=workspace_root,
    )
    mirrored_files = 0
    if mirror_dir is not None:
        mirrored_files = mirror_directory(out_dir, mirror_dir)
        print(f"[PACK-MIRROR {job.name}] mirrored {mirrored_files} files -> {mirror_dir}", flush=True)

    return {
        "output_dir": str(out_dir),
        "mirror_output_dir": str(mirror_dir) if mirror_dir is not None else None,
        "mirrored_files": mirrored_files,
        "checkpoints_downloaded": ckpt_ok,
        "checkpoint_warning": ckpt_warn,
    }


def summarize_telemetry(samples: Sequence[GpuTelemetry]) -> dict[str, Any]:
    if not samples:
        return {"samples": 0}
    utils = [s.util_pct for s in samples]
    used = [s.mem_used_mb for s in samples]
    total = samples[-1].mem_total_mb
    return {
        "samples": len(samples),
        "gpu_name": samples[-1].gpu_name,
        "mem_total_mb": round(total, 1),
        "peak_mem_used_mb": round(max(used), 1),
        "peak_mem_used_gb": round(max(used) / 1024.0, 2),
        "mean_mem_used_mb": round(sum(used) / len(used), 1),
        "peak_gpu_util_pct": round(max(utils), 1),
        "mean_gpu_util_pct": round(sum(utils) / len(utils), 1),
    }


def dry_run_pack_plan(
    manifest: PackManifest,
    *,
    gpu_mem_gb: float = 22.5,
    cpu_count: int = 12,
    ram_total_gb: float = 53.0,
    tier: str = "L4",
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Simulate dynamic VRAM-aware packing waves for a manifest without touching Colab."""
    ws_root = repo_root() if workspace_root is None else Path(workspace_root)
    hw = VmHardwareInfo(
        gpu_name=f"Simulated {tier}",
        gpu_mem_total_mb=float(gpu_mem_gb) * 1024.0,
        gpu_mem_free_mb=float(gpu_mem_gb) * 1024.0,
        gpu_mem_used_mb=0.0,
        cpu_count=int(cpu_count),
        ram_total_mb=float(ram_total_gb) * 1024.0,
        ram_avail_mb=float(ram_total_gb) * 1024.0,
    )
    sim_manifest = replace(manifest, launch_stagger_s=0.0)
    sched = PackScheduler(sim_manifest, hw, active_tier=tier)
    waves: list[list[dict[str, Any]]] = []
    now = 0.0
    while sched.has_work():
        launched = sched.select_launchable(now=now, live_telemetry=None)
        if not launched:
            break
        wave_rows = []
        for job in launched:
            st = sched.running[job.name]
            mirror_dir = resolve_mirror_output_dir(
                job.output_dir,
                explicit_mirror=job.mirror_output_dir,
                mirror_root=manifest.mirror_root,
                workspace_root=ws_root,
            )
            wave_rows.append(
                {
                    "name": job.name,
                    "slot": st.slot,
                    "booked_vram_gb": st.booked_vram_gb,
                    "booked_ram_gb": st.booked_ram_gb,
                    "output_dir": str(job.output_dir),
                    "mirror_output_dir": str(mirror_dir) if mirror_dir is not None else None,
                    "has_eval_cmd": bool(job.eval_cmd),
                    "local_inputs_count": len(job.local_inputs),
                }
            )
        waves.append(wave_rows)
        for job in launched:
            sched.mark_finished(job.name, {"status": "simulated"})
        now += 1.0

    return {
        "tier": tier,
        "gpu_mem_gb": gpu_mem_gb,
        "usable_vram_gb": round(sched.usable_vram_gb, 2),
        "cpu_count": cpu_count,
        "ram_total_gb": ram_total_gb,
        "effective_max_concurrent": sched.effective_max_concurrent,
        "wave_count": len(waves),
        "waves": waves,
        "skipped": list(sched.skipped.values()),
    }


def run_colab_pack(
    manifest: PackManifest,
    *,
    repo_dir: Path | None = None,
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """Provision ONE strongest Colab VM, pack N independent jobs concurrently, rsync outputs, stop own VM."""
    ws_root = repo_root() if repo_dir is None else Path(repo_dir)
    stage_dir = Path(tempfile.gettempdir()) / f"v3_pack_{manifest.worker}_in_stage"
    has_inputs = stage_pack_inputs(manifest.jobs, stage_dir)

    try:
        pre = wait_for_colab_slot()
    except Exception:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise
    print("[PACK-PRE] Active sessions:", json.dumps(pre, indent=2), flush=True)

    sess = ColabSession(
        worker=manifest.worker,
        tiers=tuple(manifest.tiers),
        assign_timeout_s=float(manifest.assign_timeout_s),
        high_mem=bool(manifest.high_mem),
    )
    t0 = time.time()
    telemetry_samples: list[GpuTelemetry] = []
    hw: VmHardwareInfo | None = None
    boot_info: dict[str, Any] | None = None
    scheduler: PackScheduler | None = None
    timed_out = False

    try:
        sess.start()
        print(
            f"[PACK-VM] Acquired {sess.active_tier}: {sess.session} "
            f"(balance_before={(sess.usage_before or {}).get('balance_cu')} CU)",
            flush=True,
        )
        hw = probe_vm_hardware(sess)
        print(
            f"[PACK-HW] gpu={hw.gpu_name} vram={hw.gpu_mem_total_gb:.1f}GB "
            f"(free={hw.gpu_mem_free_gb:.1f}GB) vcpus={hw.cpu_count} ram={hw.ram_total_gb:.1f}GB",
            flush=True,
        )

        # Bootstrap venv, EGL+ffmpeg, repo payload, and per-job inputs ONCE.
        boot_info = bootstrap_remote_venv(sess)
        print("[PACK-BOOTSTRAP]", json.dumps(boot_info), flush=True)
        if manifest.enable_egl:
            ensure_remote_media_deps(sess)
        payload = sync_payload(sess, repo_root=ws_root)
        r_pypath = payload["remote_pythonpath"]
        if has_inputs:
            sess.rsync_to_remote(stage_dir, DEFAULT_REMOTE_IN_ROOT, copy_links=True, delete=True)
            print(f"[PACK-INPUTS] synced per-job inputs -> {DEFAULT_REMOTE_IN_ROOT}/<job>/", flush=True)

        scheduler = PackScheduler(manifest, hw, active_tier=sess.active_tier)
        print(
            f"[PACK-PLAN] jobs={len(manifest.jobs)} effective_max_concurrent={scheduler.effective_max_concurrent} "
            f"usable_vram={scheduler.usable_vram_gb:.1f}GB/{hw.gpu_mem_total_gb:.1f}GB "
            f"stagger={manifest.launch_stagger_s:.1f}s",
            flush=True,
        )

        last_telemetry: GpuTelemetry | None = None
        while scheduler.has_work():
            now = time.time()
            if now - t0 > float(manifest.max_runtime_s):
                timed_out = True
                print(
                    f"[PACK-TIMEOUT] max_runtime_s={manifest.max_runtime_s:.0f}s reached; "
                    f"downloading partial artifacts for {len(scheduler.running)} running jobs",
                    flush=True,
                )
                for name, st in list(scheduler.running.items()):
                    dl = download_and_mirror_job(
                        sess,
                        st.job,
                        remote_out=st.remote_out,
                        excludes_download=manifest.excludes_download,
                        download_checkpoints=manifest.download_checkpoints,
                        mirror_root=manifest.mirror_root,
                        workspace_root=ws_root,
                    )
                    scheduler.mark_finished(
                        name,
                        {
                            "name": name,
                            "status": "timeout",
                            "remote_rc": None,
                            "slot": st.slot,
                            "elapsed_s": round(time.time() - st.started_at, 2),
                            **dl,
                        },
                    )
                for job in list(scheduler.pending):
                    scheduler.skipped[job.name] = {
                        "name": job.name,
                        "status": "timeout_unstarted",
                        "reason": f"max_runtime_s={manifest.max_runtime_s:.0f}s reached before launch",
                        "output_dir": str(job.output_dir),
                        "remote_rc": None,
                    }
                scheduler.pending.clear()
                break

            newly_admitted = scheduler.select_launchable(now=now, live_telemetry=last_telemetry)
            for job in newly_admitted:
                st = scheduler.running[job.name]
                run_sh = build_job_run_script(
                    job,
                    remote_pythonpath=r_pypath,
                    active_tier=sess.active_tier,
                    hw=hw,
                    slot=st.slot,
                    max_concurrent=scheduler.effective_max_concurrent,
                    enable_egl=manifest.enable_egl,
                )
                pid = launch_remote_job(sess, st, run_sh)
                print(
                    f"[PACK-LAUNCH {job.name}] pid={pid} slot={st.slot} "
                    f"booked_vram={st.booked_vram_gb:.1f}GB active={len(scheduler.running)}/{scheduler.effective_max_concurrent} "
                    f"queued={len(scheduler.pending)}",
                    flush=True,
                )

            if not scheduler.running:
                if not scheduler.pending:
                    break
                time.sleep(min(float(manifest.poll_s), 5.0))
                continue

            sleep_s = float(manifest.poll_s)
            if scheduler.pending:
                stag = scheduler.stagger_wait_s(time.time())
                if stag > 0.0:
                    sleep_s = min(sleep_s, stag + 0.5)
            time.sleep(max(0.05, sleep_s))

            telemetry, states = poll_remote_pack(sess, scheduler.running)
            if telemetry is not None:
                last_telemetry = telemetry
                telemetry_samples.append(telemetry)
                print(
                    f"[PACK-SMI] gpu_util={telemetry.util_pct:.0f}% "
                    f"vram={telemetry.mem_used_gb:.2f}/{telemetry.mem_total_gb:.2f}GB "
                    f"(free={telemetry.mem_free_gb:.2f}GB) "
                    f"active={len(scheduler.running)} queued={len(scheduler.pending)}",
                    flush=True,
                )

            finished_names: list[tuple[str, int]] = []
            for name, st in list(scheduler.running.items()):
                info = states.get(name)
                if not info:
                    continue
                st.last_log_line = max(st.last_log_line, int(info["total_lines"]) + 1)
                for line in info.get("lines", ()):
                    print(f"[{name}] {line}", flush=True)
                if not info["alive"] and info["rc"] is not None:
                    finished_names.append((name, int(info["rc"])))

            for name, rc_val in finished_names:
                st = scheduler.running[name]
                st.remote_rc = rc_val
                print(
                    f"[PACK-JOB-DONE {name}] rc={rc_val} elapsed={time.time() - st.started_at:.1f}s",
                    flush=True,
                )
                dl = download_and_mirror_job(
                    sess,
                    st.job,
                    remote_out=st.remote_out,
                    excludes_download=manifest.excludes_download,
                    download_checkpoints=manifest.download_checkpoints,
                    mirror_root=manifest.mirror_root,
                    workspace_root=ws_root,
                )
                scheduler.mark_finished(
                    name,
                    {
                        "name": name,
                        "status": "ok" if rc_val == 0 else "failed",
                        "remote_rc": rc_val,
                        "slot": st.slot,
                        "elapsed_s": round(time.time() - st.started_at, 2),
                        **dl,
                    },
                )
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        # Strictly stop ONLY our own VM session (NEVER stop --all).
        stop_res = sess.stop()
        try:
            post = colab_sessions(None)
        except Exception as exc:
            post = {"count": -1, "error": str(exc)}
        try:
            u_now = colab_usage(sess.config_path) if sess.config_path.exists() else colab_usage(None)
        except Exception as exc:
            u_now = {"balance_cu": None, "error": str(exc)}
        print(
            f"[PACK-SLOT-FREE] tier={sess.active_tier} elapsed={time.time() - t0:.1f}s "
            f"stop={stop_res.get('stopped')} cu_spent={float(stop_res.get('cu_spent', 0.0)):.3f} "
            f"post_sessions={post.get('count', -1)} balance_cu={u_now.get('balance_cu')} "
            f"stop_all_sessions=False",
            flush=True,
        )

    jobs_summary: dict[str, Any] = {}
    if scheduler is not None:
        jobs_summary.update(scheduler.completed)
        jobs_summary.update(scheduler.skipped)

    all_ok = (
        not timed_out
        and bool(jobs_summary)
        and all(row.get("status") == "ok" and row.get("remote_rc") == 0 for row in jobs_summary.values())
    )
    summary = {
        "schema": "goose-v03r3-v3-colab-pack-v1",
        "worker": manifest.worker,
        "tier": sess.active_tier,
        "stop_all_sessions": False,
        "all_jobs_ok": all_ok,
        "timed_out": timed_out,
        "elapsed_s": round(time.time() - t0, 2),
        "hardware": asdict(hw) if hw is not None else None,
        "bootstrap": boot_info,
        "effective_max_concurrent": scheduler.effective_max_concurrent if scheduler is not None else None,
        "telemetry": summarize_telemetry(telemetry_samples),
        "jobs": jobs_summary,
        "stop": stop_res,
        "post_sessions": post,
        "balance_cu": u_now.get("balance_cu"),
    }
    if summary_out is not None:
        s_path = Path(summary_out)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=None, help="Path to JSON job manifest")
    ap.add_argument("--worker", default=None, help="Override manifest Colab worker name")
    ap.add_argument("--tiers", nargs="+", default=None, help="Override GPU tier order (default: G4 H100 A100 L4 T4)")
    ap.add_argument("--max-concurrent", type=int, default=None, help="Hard cap on simultaneous jobs on the VM")
    ap.add_argument("--vram-reserve-gb", type=float, default=None, help="Reserved GPU VRAM safety buffer (GB)")
    ap.add_argument(
        "--live-vram-headroom-gb",
        type=float,
        default=None,
        help="Extra live nvidia-smi free VRAM required before admitting another concurrent job (GB)",
    )
    ap.add_argument("--launch-stagger-s", type=float, default=None, help="Seconds between concurrent job launches")
    ap.add_argument("--poll-s", type=float, default=None, help="Seconds between batched nvidia-smi + log polls")
    ap.add_argument("--max-runtime-s", type=float, default=None, help="Maximum VM wall runtime before partial download")
    ap.add_argument("--assign-timeout-s", type=float, default=None, help="Per-tier Colab assign timeout (s)")
    ap.add_argument("--high-mem", action="store_true", help="Request high-mem shape on multi-shape tiers (e.g. A100 80GB)")
    ap.add_argument("--no-egl", action="store_true", help="Skip EGL+ffmpeg remote media setup")
    ap.add_argument("--strict-vram", action="store_true", help="Skip jobs whose min_gpu_mem_gb exceeds usable VRAM")
    ap.add_argument("--no-checkpoints", action="store_true", help="Skip downloading *.pt checkpoints")
    ap.add_argument("--mirror-root", type=Path, default=None, help="Companion workspace root to mirror outputs into")
    ap.add_argument("--summary-out", type=Path, default=None, help="Write JSON pack run summary to this path")
    ap.add_argument("--dry-run-plan", action="store_true", help="Validate manifest & simulate packing waves locally")
    ap.add_argument("--gpu-mem-gb", type=float, default=22.5, help="Simulated GPU VRAM (GB) for --dry-run-plan")
    ap.add_argument("--sim-tier", default="L4", help="Simulated GPU tier name for --dry-run-plan")
    ap.add_argument("--sim-vcpus", type=int, default=12, help="Simulated vCPU count for --dry-run-plan")
    ap.add_argument("--sim-ram-gb", type=float, default=53.0, help="Simulated host RAM (GB) for --dry-run-plan")
    ap.add_argument("--print-capacity-table", action="store_true", help="Print V3 VRAM & GPU tier packing reference table")
    return ap


def _apply_cli_overrides(manifest: PackManifest, args: argparse.Namespace) -> PackManifest:
    updates: dict[str, Any] = {}
    if args.worker is not None:
        updates["worker"] = str(args.worker)
    if args.tiers is not None:
        updates["tiers"] = tuple(str(t) for t in args.tiers)
    if args.max_concurrent is not None:
        updates["max_concurrent"] = int(args.max_concurrent)
    if args.vram_reserve_gb is not None:
        updates["vram_reserve_gb"] = float(args.vram_reserve_gb)
    if args.live_vram_headroom_gb is not None:
        updates["live_vram_headroom_gb"] = float(args.live_vram_headroom_gb)
    if args.launch_stagger_s is not None:
        updates["launch_stagger_s"] = float(args.launch_stagger_s)
    if args.poll_s is not None:
        updates["poll_s"] = float(args.poll_s)
    if args.max_runtime_s is not None:
        updates["max_runtime_s"] = float(args.max_runtime_s)
    if args.assign_timeout_s is not None:
        updates["assign_timeout_s"] = float(args.assign_timeout_s)
    if args.high_mem:
        updates["high_mem"] = True
    if args.no_egl:
        updates["enable_egl"] = False
    if args.strict_vram:
        updates["strict_vram"] = True
    if args.no_checkpoints:
        updates["download_checkpoints"] = False
    if args.mirror_root is not None:
        updates["mirror_root"] = normalize_host_path(args.mirror_root)
    if not updates:
        return manifest
    return replace(manifest, **updates)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.print_capacity_table:
        table = {
            "task_profiles": V3_TASK_VRAM_PROFILES,
            "tier_profiles": TIER_HARDWARE_PROFILES,
            "recommendations": {
                tier: recommend_packing_capacity(
                    float(prof["vram_gb"]),
                    cpu_count=int(prof["vcpus"]),
                    ram_total_gb=float(prof["ram_gb"]),
                )
                for tier, prof in TIER_HARDWARE_PROFILES.items()
            },
        }
        print(json.dumps(table, indent=2))
        return

    if args.manifest is None:
        raise SystemExit("error: --manifest is required unless --print-capacity-table is set")

    manifest = load_pack_manifest(args.manifest)
    manifest = _apply_cli_overrides(manifest, args)

    if args.dry_run_plan:
        plan = dry_run_pack_plan(
            manifest,
            gpu_mem_gb=float(args.gpu_mem_gb),
            cpu_count=int(args.sim_vcpus),
            ram_total_gb=float(args.sim_ram_gb),
            tier=str(args.sim_tier),
        )
        print(json.dumps(plan, indent=2))
        return

    res = run_colab_pack(manifest, summary_out=args.summary_out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
