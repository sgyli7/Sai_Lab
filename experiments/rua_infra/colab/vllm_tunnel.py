"""Colab vLLM Stateful Server & SSH Tunnel Manager for Layer 3 System 2.

Launches ``vLLM`` with ``--enable-prefix-caching`` and ``--enable-chunked-prefill``
inside a detached ``tmux`` session on a ``rua-*`` Colab GPU instance:
- ``G4 / H100``: serves ``Qwen/Qwen4-35B-A3B``
- ``L4`` fallback (when Goose PPO occupies high-tier GPUs): serves ``Qwen/Qwen3.5-4B`` or ``Qwen/Qwen3.5-2B``
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request

from .slot_coordinator import COLAB_EXEC, ColabSlotCoordinator


class ColabVllmTunnel:
    """Manages remote prefix-cached vLLM server + local port tunnel."""

    def __init__(
        self,
        *,
        local_port: int = 18080,
        remote_port: int = 8000,
        job_tag: str = "system2",
    ) -> None:
        self.local_port = int(local_port)
        self.remote_port = int(remote_port)
        self.coord = ColabSlotCoordinator(job_tag=job_tag)
        self.session_name: str | None = None
        self.gpu_hw: str | None = None
        self.model_id: str | None = None
        self._tunnel_proc: subprocess.Popen[bytes] | None = None

    @staticmethod
    def select_model_for_gpu(gpu: str) -> str:
        g = gpu.upper()
        if g in ("G4", "H100"):
            return "Qwen/Qwen4-35B-A3B"
        if g == "A100":
            return "Qwen/Qwen4-35B-A3B"
        return "Qwen/Qwen3.5-2B"

    def start_server(self, *, tier: str = "heavy", model_override: str | None = None) -> dict[str, str]:
        self.session_name, self.gpu_hw = self.coord.provision(role="s2", tier=tier, reuse_existing=True)
        self.model_id = model_override or self.select_model_for_gpu(self.gpu_hw)
        # Setup vLLM venv & launch inside detached tmux with prefix caching + chunked prefill
        launch = (
            "set -e; "
            "if ! command -v vllm >/dev/null 2>&1 && [ ! -x /content/s2_venv/bin/vllm ]; then "
            "  uv venv --python 3.12 /content/s2_venv && "
            "  uv pip install --python /content/s2_venv/bin/python -q vllm; "
            "fi; "
            "VLLM_BIN=$(command -v vllm || echo /content/s2_venv/bin/vllm); "
            "tmux kill-session -t rua_vllm 2>/dev/null || true; "
            f"tmux new-session -d -s rua_vllm "
            f"\"$VLLM_BIN serve {shlex.quote(self.model_id)} "
            f"--host 127.0.0.1 --port {self.remote_port} "
            f"--enable-prefix-caching --enable-chunked-prefill "
            f"--max-model-len 16384 --gpu-memory-utilization 0.88 "
            f"2>&1 | tee /content/rua_vllm.log\""
        )
        res = self.coord.ssh_exec(self.session_name, launch, timeout_s=480.0)
        if res.returncode != 0:
            raise RuntimeError(f"Failed launching remote vLLM: {res.stderr or res.stdout}")
        return {
            "session": self.session_name,
            "gpu": self.gpu_hw,
            "model": self.model_id,
            "endpoint_hint": f"http://127.0.0.1:{self.local_port}/v1",
        }

    def open_tunnel(self) -> int:
        if not self.session_name:
            raise RuntimeError("Call start_server() or attach to a session first")
        ssh_host = {
            "G4": "colab-g4",
            "H100": "colab-h100",
            "A100": "colab-a100-hm",
            "L4": "colab-l4",
            "T4": "colab-t4",
        }.get((self.gpu_hw or "").upper(), "colab-l4")
        fwd_cmd = (
            f"ssh -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N "
            f"-L {self.local_port}:127.0.0.1:{self.remote_port} {ssh_host}"
        )
        if sys.platform == "win32":
            cmd = ["wsl", "-d", "Ubuntu-24.04", "-u", "sai", "--", "bash", "-lc", fwd_cmd]
        else:
            cmd = ["bash", "-lc", fwd_cmd]
        self._tunnel_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return self._tunnel_proc.pid

    def health_check(self, *, timeout_s: float = 3.0) -> bool:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.local_port}/v1/models", timeout=timeout_s
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    def stop(self) -> None:
        if self._tunnel_proc is not None:
            self._tunnel_proc.terminate()
            self._tunnel_proc = None
        if self.session_name:
            self.coord.stop_session(self.session_name)
            self.session_name = None


def main() -> None:
    parser = argparse.ArgumentParser(description="RUA System 2 Colab vLLM Tunnel")
    parser.add_argument("--local-port", type=int, default=18080)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    tun = ColabVllmTunnel(local_port=args.local_port)
    if args.check_only:
        print(json.dumps({"local_endpoint_alive": tun.health_check()}))


if __name__ == "__main__":
    main()
