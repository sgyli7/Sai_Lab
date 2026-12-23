"""Safe Opt-In Colab vLLM Serving Helper for Level 1.5 Midbrain.

Checks whether a local/tunneled OpenAI-compatible endpoint (``RUA_LLM_BASE_URL``
or ``http://127.0.0.1:18080/v1``) is already live, or audits Colab spare GPU
capacity via ``ColabSlotCoordinator`` to optionally launch an isolated
``rua-midbrain-*`` vLLM server.

Recommended native multimodal Qwen3.5 / Qwen4 models & GPU sizing:
- ``Qwen/Qwen4-35B-A3B-FP8``: ``--gpu G4`` (96 GB VRAM)
- ``Qwen/Qwen3.5-9B``: ``--gpu L4`` (24 GB VRAM)
- ``Qwen/Qwen3.5-4B``: ``--gpu T4`` or ``--gpu L4`` (16-24 GB VRAM)

Strict Safety Invariants:
- Read-only by default (NEVER provisions a Colab VM unless ``--launch`` is
  explicitly passed).
- Strictly uses ``rua-midbrain-*`` session names and isolated config
  ``/tmp/rua_midbrain.json``.
- NEVER touches, stops, or mutates any foreign Colab session (e.g. concurrent
  Goose training sessions like ``gpu-l4-s-ut-ass1a0-1k41djqpr8s5y``).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from typing import Any
import urllib.request

from ..colab.slot_coordinator import ColabSlotCoordinator, ColabUsageReport
from .async_llm_client import DEFAULT_LLM_BASE_URL

RECOMMENDED_MIDBRAIN_MODELS: tuple[str, ...] = (
    "Qwen/Qwen4-35B-A3B-FP8",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-4B",
)
RECOMMENDED_MODEL_GPU_GUIDE: dict[str, str] = {
    "Qwen/Qwen4-35B-A3B-FP8": "--gpu G4 (96 GB VRAM)",
    "Qwen/Qwen3.5-9B": "--gpu L4 (24 GB VRAM)",
    "Qwen/Qwen3.5-4B": "--gpu T4/L4 (16-24 GB VRAM)",
}
MIDBRAIN_SESSION_PREFIX = "rua-midbrain-"


def check_endpoint_health(
    base_url: str | None = None,
    *,
    api_key: str | None = None,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Check whether an OpenAI-compatible ``/v1/models`` endpoint is reachable."""
    resolved_url = (
        base_url
        if base_url is not None
        else os.environ.get("RUA_LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    ).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("RUA_LLM_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    models_url = f"{resolved_url}/models"
    req = urllib.request.Request(models_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            status = int(resp.status)
            body = json.loads(resp.read().decode("utf-8"))
        model_ids = [
            str(m["id"])
            for m in body.get("data", [])
            if isinstance(m, dict) and "id" in m
        ]
        return {
            "alive": status == 200,
            "base_url": resolved_url,
            "http_status": status,
            "models": model_ids,
            "error": None,
        }
    except Exception as exc:
        return {
            "alive": False,
            "base_url": resolved_url,
            "http_status": None,
            "models": [],
            "error": str(exc),
        }


def audit_colab_capacity(
    *,
    tier: str = "throughput",
    coordinator: ColabSlotCoordinator | None = None,
) -> dict[str, Any]:
    """Read-only Colab quota and session audit; explicitly lists protected foreign sessions."""
    coord = coordinator or ColabSlotCoordinator(job_tag="midbrain")
    try:
        report: ColabUsageReport = coord.audit()
    except Exception as exc:
        return {
            "colab_reachable": False,
            "error": str(exc),
            "protected_foreign_sessions": [],
            "midbrain_sessions": [],
            "recommended_plan": [],
        }

    foreign_sessions = [s.name for s in report.sessions if not s.is_rua_owned]
    midbrain_sessions = [
        {"name": s.name, "hardware": s.hardware}
        for s in report.rua_sessions
        if s.name.startswith(MIDBRAIN_SESSION_PREFIX)
    ]
    plan = coord.recommend_tier_plan(report, tier=tier)
    return {
        "colab_reachable": True,
        "balance_cu": report.balance_cu,
        "usage_rate_per_hr": report.usage_rate_per_hr,
        "active_assignments": report.active_assignments,
        "protected_foreign_sessions": foreign_sessions,
        "midbrain_sessions": midbrain_sessions,
        "recommended_plan": [{"gpu": g, "high_mem": hm} for g, hm in plan],
        "has_spare_capacity_estimate": bool(report.balance_cu >= 10.0),
        "error": None,
    }


def build_vllm_launch_command(
    *,
    model_id: str = RECOMMENDED_MIDBRAIN_MODELS[0],
    remote_port: int = 8000,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.85,
) -> str:
    """Build detached tmux vLLM launch script for a ``rua-midbrain-*`` Colab VM."""
    return (
        "set -e; "
        "if ! command -v vllm >/dev/null 2>&1 && [ ! -x /content/midbrain_venv/bin/vllm ]; then "
        "  uv venv --python 3.12 /content/midbrain_venv && "
        "  uv pip install --python /content/midbrain_venv/bin/python -q vllm; "
        "fi; "
        "VLLM_BIN=$(command -v vllm || echo /content/midbrain_venv/bin/vllm); "
        "tmux kill-session -t rua_midbrain_vllm 2>/dev/null || true; "
        f"tmux new-session -d -s rua_midbrain_vllm "
        f"\"$VLLM_BIN serve {shlex.quote(model_id)} "
        f"--host 127.0.0.1 --port {int(remote_port)} "
        f"--enable-prefix-caching --enable-chunked-prefill "
        f"--max-model-len {int(max_model_len)} "
        f"--gpu-memory-utilization {float(gpu_memory_utilization):.2f} "
        f"2>&1 | tee /content/rua_midbrain_vllm.log\""
    )


def launch_midbrain_vllm(
    *,
    model_id: str = RECOMMENDED_MIDBRAIN_MODELS[0],
    local_port: int = 18080,
    remote_port: int = 8000,
    tier: str = "throughput",
    dry_run: bool = True,
    coordinator: ColabSlotCoordinator | None = None,
) -> dict[str, Any]:
    """Optionally provision an isolated ``rua-midbrain-*`` Colab GPU & launch vLLM.

    Defaults to ``dry_run=True`` so callers never accidentally allocate a GPU
    or disturb concurrent training jobs.
    """
    coord = coordinator or ColabSlotCoordinator(job_tag="midbrain")
    launch_cmd = build_vllm_launch_command(model_id=model_id, remote_port=remote_port)
    if dry_run:
        audit = audit_colab_capacity(tier=tier, coordinator=coord)
        return {
            "dry_run": True,
            "model_id": model_id,
            "target_session_prefix": MIDBRAIN_SESSION_PREFIX,
            "endpoint_hint": f"http://127.0.0.1:{int(local_port)}/v1",
            "launch_command": launch_cmd,
            "colab_audit": audit,
        }

    session_name, gpu_hw = coord.provision(role="midbrain", tier=tier, reuse_existing=True)
    if not session_name.startswith(MIDBRAIN_SESSION_PREFIX):
        raise ValueError(
            f"Safety guard refused non-midbrain session {session_name!r}; expected prefix {MIDBRAIN_SESSION_PREFIX!r}"
        )
    res = coord.ssh_exec(session_name, launch_cmd, timeout_s=480.0)
    if res.returncode != 0:
        raise RuntimeError(f"Failed launching midbrain vLLM on {session_name}: {res.stderr or res.stdout}")

    ssh_host = {
        "G4": "colab-g4",
        "H100": "colab-h100",
        "A100": "colab-a100-hm",
        "L4": "colab-l4",
        "T4": "colab-t4",
    }.get(gpu_hw.upper(), "colab-l4")
    tunnel_cmd = (
        f"ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N "
        f"-L {int(local_port)}:127.0.0.1:{int(remote_port)} {ssh_host}"
    )
    return {
        "dry_run": False,
        "session_name": session_name,
        "gpu": gpu_hw,
        "model_id": model_id,
        "endpoint_hint": f"http://127.0.0.1:{int(local_port)}/v1",
        "tunnel_command": tunnel_cmd,
    }


def stop_midbrain_sessions(
    *,
    coordinator: ColabSlotCoordinator | None = None,
) -> list[str]:
    """Stop ONLY ``rua-midbrain-*`` Colab sessions; strictly preserves all foreign sessions."""
    coord = coordinator or ColabSlotCoordinator(job_tag="midbrain")
    rep = coord.audit()
    stopped: list[str] = []
    for sess in rep.rua_sessions:
        if sess.name.startswith(MIDBRAIN_SESSION_PREFIX):
            coord.stop_session(sess.name)
            stopped.append(sess.name)
    return stopped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Safe RUA Level 1.5 Midbrain Endpoint & Colab vLLM Helper"
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL (default: $RUA_LLM_BASE_URL or http://127.0.0.1:18080/v1)",
    )
    parser.add_argument("--audit-colab", action="store_true", help="Read-only audit of Colab GPU capacity")
    parser.add_argument(
        "--launch",
        action="store_true",
        help="OPT-IN: actually provision rua-midbrain-* on Colab and start vLLM",
    )
    parser.add_argument(
        "--model",
        default=RECOMMENDED_MIDBRAIN_MODELS[0],
        help=f"Model ID to serve (default: {RECOMMENDED_MIDBRAIN_MODELS[0]})",
    )
    parser.add_argument("--local-port", type=int, default=18080)
    parser.add_argument("--remote-port", type=int, default=8000)
    parser.add_argument("--tier", choices=("throughput", "heavy"), default="throughput")
    parser.add_argument(
        "--stop",
        "--stop-midbrain",
        dest="stop_midbrain",
        action="store_true",
        help="Stop ONLY rua-midbrain-* sessions (never touches foreign/Goose sessions)",
    )
    args = parser.parse_args(argv)

    if args.stop_midbrain:
        stopped = stop_midbrain_sessions()
        print(json.dumps({"stopped_midbrain_sessions": stopped}, indent=2, ensure_ascii=False))
        return 0

    health = check_endpoint_health(args.base_url)
    out: dict[str, Any] = {"endpoint_health": health}

    if args.launch:
        out["launch_result"] = launch_midbrain_vllm(
            model_id=args.model,
            local_port=args.local_port,
            remote_port=args.remote_port,
            tier=args.tier,
            dry_run=False,
        )
    elif args.audit_colab:
        out["colab_audit"] = audit_colab_capacity(tier=args.tier)

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
