"""Unit tests for Colab launcher CU ledger, dynamic 400/800 cap policy, tier fallback, and proxy stripping."""

from __future__ import annotations

import json
import subprocess
from unittest.mock import patch

import pytest

from . import launcher
from .launcher import (
    BASE_CU_CAP,
    ColabBudgetExceeded,
    ColabLedger,
    ColabProvisionError,
    ColabSession,
    EXTENDED_CU_CAP,
    proxy_free_env,
)


def test_proxy_free_env_strips_all_proxy_vars():
    sample = {
        "PATH": "/usr/bin",
        "http_proxy": "http://127.0.0.1:10808",
        "https_proxy": "http://127.0.0.1:10808",
        "HTTP_PROXY": "http://127.0.0.1:10808",
        "HTTPS_PROXY": "http://127.0.0.1:10808",
        "all_proxy": "socks5://127.0.0.1:10808",
        "ALL_PROXY": "socks5://127.0.0.1:10808",
    }
    cleaned = proxy_free_env(sample)
    assert cleaned == {"PATH": "/usr/bin"}


def test_cu_ledger_dynamic_400_to_800_cap_and_hard_block(tmp_path):
    ledger_file = tmp_path / "colab_ledger.jsonl"
    ledger = ColabLedger(ledger_file)

    # Initial check: 0 spent, cap=400
    b0 = ledger.check_budget(verified_skills=0)
    assert b0["cap_cu"] == BASE_CU_CAP
    assert b0["cumulative_cu_spent"] == 0.0

    # Spend 405 CU -> blocked when verified_skills < 2
    ledger.append({"event": "session_end", "cu_spent": 405.0})
    with pytest.raises(ColabBudgetExceeded, match="Base Colab cap"):
        ledger.check_budget(verified_skills=1)

    # Conditional extension to 800 CU unlocked when >= 2 skills passed verifier
    b1 = ledger.check_budget(verified_skills=2)
    assert b1["cap_cu"] == EXTENDED_CU_CAP
    assert b1["remaining_cu"] == pytest.approx(395.0)

    # Spend another 400 CU (total 805 >= 800) -> hard blocked regardless of verified_skills
    ledger.append({"event": "session_end", "cu_spent": 400.0})
    with pytest.raises(ColabBudgetExceeded, match="Hard Colab cap"):
        ledger.check_budget(verified_skills=4)


def test_tier_fallback_timeout_and_503_then_success(tmp_path):
    ledger = ColabLedger(tmp_path / "ledger.jsonl")
    calls = []

    def fake_run(args, *, config_path=None, timeout=None):
        calls.append(tuple(args))
        if args[0] == "usage":
            return subprocess.CompletedProcess(
                args, 0, stdout="Current balance: 1000.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", stderr=""
            )
        if args[0] == "sessions":
            return subprocess.CompletedProcess(args, 0, stdout="[colab] No active sessions found on server.\n", stderr="")
        if args[0] == "stop":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "new":
            tier = args[args.index("--gpu") + 1]
            if tier == "H100":
                raise subprocess.TimeoutExpired(args, timeout)
            if tier == "G4":
                return subprocess.CompletedProcess(args, 1, stdout="", stderr="HTTP 503 Unavailable")
            if tier == "A100":
                return subprocess.CompletedProcess(args, 0, stdout="Assigned A100", stderr="")
        raise AssertionError(f"Unexpected call {args}")

    with patch.object(launcher, "_run_colab_cli", side_effect=fake_run):
        with ColabSession("testw", ledger=ledger, verified_skills=0) as sess:
            assert sess.active_tier == "A100"
            assert [a.tier for a in sess.attempts] == ["H100", "G4", "A100"]
            assert sess.attempts[0].ok is False and "Timed out" in sess.attempts[0].detail
            assert sess.attempts[1].ok is False and "503" in sess.attempts[1].detail
            assert sess.attempts[2].ok is True

    events = ledger.read_events()
    assert [e["event"] for e in events] == ["session_start", "session_end"]
    assert events[-1]["active_sessions_after_stop"] == 0


def test_tier_fallback_all_fail_raises_provision_error(tmp_path):
    ledger = ColabLedger(tmp_path / "ledger.jsonl")

    def fake_run(args, *, config_path=None, timeout=None):
        if args[0] == "usage":
            return subprocess.CompletedProcess(args, 0, stdout="Current balance: 1000.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", stderr="")
        if args[0] == "stop":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "new":
            return subprocess.CompletedProcess(args, 1, stdout="", stderr="503")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    with patch.object(launcher, "_run_colab_cli", side_effect=fake_run):
        with pytest.raises(ColabProvisionError):
            ColabSession("failw", tiers=("H100", "T4"), ledger=ledger, verified_skills=0).start()


def test_timeout_cleans_up_orphaned_server_endpoint(tmp_path):
    ledger = ColabLedger(tmp_path / "ledger.jsonl")
    stopped = []
    calls = {"sessions": 0}

    def fake_run(args, *, config_path=None, timeout=None):
        if args[0] == "usage":
            return subprocess.CompletedProcess(
                args, 0, stdout="Current balance: 1000.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", stderr=""
            )
        if args[0] == "sessions":
            calls["sessions"] += 1
            if calls["sessions"] == 1:
                return subprocess.CompletedProcess(args, 0, stdout="[colab] No active sessions found on server.\n", stderr="")
            return subprocess.CompletedProcess(
                args, 0, stdout="[?] gpu-g4-s-orphan-123 | Hardware: G4 | Shape: Standard | Variant: GPU\n", stderr=""
            )
        if args[0] == "stop":
            stopped.append(args[2])
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "new":
            tier = args[args.index("--gpu") + 1]
            if tier == "G4":
                raise subprocess.TimeoutExpired(args, timeout)
            return subprocess.CompletedProcess(args, 0, stdout="Assigned T4", stderr="")
        raise AssertionError(f"Unexpected call {args}")

    with patch.object(launcher, "_run_colab_cli", side_effect=fake_run):
        with ColabSession("orphan", tiers=("G4", "T4"), ledger=ledger, verified_skills=0) as sess:
            assert sess.active_tier == "T4"
    assert "gpu-g4-s-orphan-123" in stopped


def test_delayed_timeout_orphan_cleaned_without_touching_other_workers(tmp_path):
    ledger = ColabLedger(tmp_path / "ledger.jsonl")
    stopped = []
    calls = {"sessions": 0}
    other_cfg = launcher.Path("/tmp/colab_other_worker_unit_test.json")
    other_cfg.write_text('{"goose-other": {"endpoint": "gpu-t4-s-other-999"}}', encoding="utf-8")
    try:
        def fake_run(args, *, config_path=None, timeout=None):
            if args[0] == "usage":
                return subprocess.CompletedProcess(
                    args, 0, stdout="Current balance: 1000.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", stderr=""
                )
            if args[0] == "sessions":
                calls["sessions"] += 1
                if calls["sessions"] <= 2:
                    # Before L4 attempt and immediately after timeout: orphan not registered yet
                    return subprocess.CompletedProcess(
                        args, 0, stdout="[?] gpu-t4-s-other-999 | Hardware: T4 | Shape: Standard | Variant: GPU\n", stderr=""
                    )
                if "gpu-l4-s-delayed-777" in stopped:
                    return subprocess.CompletedProcess(
                        args, 0, stdout="[?] gpu-t4-s-other-999 | Hardware: T4 | Shape: Standard | Variant: GPU\n", stderr=""
                    )
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout=(
                        "[?] gpu-t4-s-other-999 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
                        "[?] gpu-l4-s-delayed-777 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
                    ),
                    stderr="",
                )
            if args[0] == "stop":
                stopped.append(args[2])
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            if args[0] == "new":
                tier = args[args.index("--gpu") + 1]
                if tier == "L4":
                    raise subprocess.TimeoutExpired(args, timeout)
                return subprocess.CompletedProcess(args, 0, stdout="Assigned T4", stderr="")
            raise AssertionError(f"Unexpected call {args}")

        with patch.object(launcher, "_run_colab_cli", side_effect=fake_run):
            with ColabSession(
                "delaytest", tiers=("L4", "T4"), assign_timeout_s=0.05, ledger=ledger, verified_skills=0
            ) as sess:
                assert sess.active_tier == "T4"
        assert "gpu-l4-s-delayed-777" in stopped
        assert "gpu-t4-s-other-999" not in stopped
    finally:
        other_cfg.unlink(missing_ok=True)


def test_known_other_endpoints_protects_cpu_and_highmem_vms(tmp_path):
    ledger = ColabLedger(tmp_path / "ledger.jsonl")
    stopped = []
    calls = {"sessions": 0}
    other_cfg = launcher.Path("/tmp/colab_other_cpu_unit_test.json")
    other_cfg.write_text(
        '{"goose-a": {"endpoint": "m-s-use4a10-2nh6lja283nzt"}, "goose-b": {"endpoint": "m-hm-usc1a0-abc123def"}}',
        encoding="utf-8",
    )
    try:
        def fake_run(args, *, config_path=None, timeout=None):
            if args[0] == "usage":
                return subprocess.CompletedProcess(
                    args, 0, stdout="Current balance: 1000.00 compute units\nUsage rate: 0.08/hr\nActive assignments: 2\n", stderr=""
                )
            if args[0] == "sessions":
                calls["sessions"] += 1
                if calls["sessions"] == 1:
                    return subprocess.CompletedProcess(args, 0, stdout="[colab] No active sessions found on server.\n", stderr="")
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout=(
                        "[?] m-s-use4a10-2nh6lja283nzt | Hardware: CPU | Shape: Standard | Variant: DEFAULT\n"
                        "[?] m-hm-usc1a0-abc123def | Hardware: CPU | Shape: HighMem | Variant: DEFAULT\n"
                        "[?] m-s-orphan-dead999 | Hardware: CPU | Shape: Standard | Variant: DEFAULT\n"
                    ),
                    stderr="",
                )
            if args[0] == "stop":
                stopped.append(args[2])
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
            if args[0] == "new":
                return subprocess.CompletedProcess(args, 1, stdout="", stderr="503")
            raise AssertionError(f"Unexpected call {args}")

        with patch.object(launcher, "_run_colab_cli", side_effect=fake_run):
            with pytest.raises(ColabProvisionError):
                ColabSession("cpugap", tiers=("CPU_HIGHMEM",), ledger=ledger, verified_skills=0).start()
        assert "m-s-use4a10-2nh6lja283nzt" not in stopped
        assert "m-hm-usc1a0-abc123def" not in stopped
        assert "m-s-orphan-dead999" in stopped
    finally:
        other_cfg.unlink(missing_ok=True)


def test_active_assignment_cap_3_fails_fast_and_tier_cli_flags(tmp_path):
    ledger = ColabLedger(tmp_path / "ledger.jsonl")
    sess = ColabSession("flags", tiers=("L4", "A100", "V5E1", "CPU", "CPU_HIGHMEM"), high_mem=True, ledger=ledger, verified_skills=0)
    assert sess._new_cmd_for_tier("L4") == ["new", "-s", "goose-flags", "--gpu", "L4"]
    assert sess._new_cmd_for_tier("A100") == ["new", "-s", "goose-flags", "--gpu", "A100", "--high-mem"]
    assert sess._new_cmd_for_tier("V5E1") == ["new", "-s", "goose-flags", "--tpu", "V5E1"]
    assert sess._new_cmd_for_tier("CPU") == ["new", "-s", "goose-flags"]
    assert sess._new_cmd_for_tier("CPU_HIGHMEM") == ["new", "-s", "goose-flags", "--high-mem"]

    new_called = []

    def fake_run(args, *, config_path=None, timeout=None):
        if args[0] == "usage":
            return subprocess.CompletedProcess(
                args, 0, stdout="Current balance: 1000.00 compute units\nUsage rate: 5.00/hr\nActive assignments: 3\n", stderr=""
            )
        if args[0] == "new":
            new_called.append(args)
        raise AssertionError(f"Unexpected call {args}")

    with patch.object(launcher, "_run_colab_cli", side_effect=fake_run):
        with pytest.raises(ColabProvisionError, match="3/3 active assignments busy"):
            sess.start()
    assert new_called == []


def test_cu_ledger_concurrent_sessions_no_double_count(tmp_path):
    ledger = ColabLedger(tmp_path / "concurrent_ledger.jsonl")
    # Overlapping concurrent sessions: 2800 -> 2790 (w1) and 2798 -> 2786 (w2) => true spend = 14.0, not 22.0
    ledger.append({"event": "session_start", "balance_before_cu": 2800.0})
    ledger.append({"event": "session_start", "balance_before_cu": 2798.0})
    ledger.append({"event": "session_end", "balance_before_cu": 2800.0, "balance_after_cu": 2790.0, "cu_spent": 10.0})
    ledger.append({"event": "session_end", "balance_before_cu": 2798.0, "balance_after_cu": 2786.0, "cu_spent": 12.0})
    assert ledger.cumulative_spent_cu() == pytest.approx(14.0)

    # Minor out-of-order concurrent read (2787.0 logged after 2786.0) must not double-count
    ledger.append({"event": "session_start", "balance_before_cu": 2787.0})
    assert ledger.cumulative_spent_cu() == pytest.approx(14.0)

    # Account top-up (+500 CU) preserves prior 14.0 CU spend and resets baseline
    ledger.append({"event": "session_start", "balance_before_cu": 3286.0})
    ledger.append({"event": "session_end", "balance_before_cu": 3286.0, "balance_after_cu": 3280.0, "cu_spent": 6.0})
    assert ledger.cumulative_spent_cu() == pytest.approx(20.0)



