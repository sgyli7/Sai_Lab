"""Unit tests for single-VM multi-job Colab GPU packer (colab_pack.py)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from . import colab_pack
from .colab_pack import (
    DEFAULT_REMOTE_IN_ROOT,
    DEFAULT_REMOTE_OUT_ROOT,
    DEFAULT_TIERS,
    GpuTelemetry,
    PackJob,
    PackManifest,
    PackScheduler,
    VmHardwareInfo,
    build_job_run_script,
    dry_run_pack_plan,
    estimate_max_concurrent,
    load_pack_manifest,
    main as pack_main,
    mirror_directory,
    normalize_host_path,
    parse_batched_poll_output,
    parse_nvidia_smi_csv,
    parse_pack_manifest,
    parse_vm_hardware_probe,
    recommend_packing_capacity,
    resolve_mirror_output_dir,
    run_colab_pack,
    stage_pack_inputs,
)


def test_normalize_host_path_cross_platform(tmp_path):
    win_str = r"S:\Works\Sai_Labs\Bevy_Sim2Sim\artifacts\run1"
    wsl_str = "/mnt/s/Works/Sai_Labs/Bevy_Sim2Sim/artifacts/run1"

    p_posix = normalize_host_path(win_str, base_dir=tmp_path, platform_name="posix")
    assert str(p_posix).replace("\\", "/") == wsl_str

    p_win = normalize_host_path(wsl_str, base_dir=tmp_path, platform_name="nt")
    assert str(p_win).lower().replace("/", "\\") == win_str.lower()

    p_rel = normalize_host_path("out/job_a", base_dir=tmp_path, platform_name=os.name)
    assert p_rel == tmp_path / "out/job_a"


def test_manifest_parsing_and_validation(tmp_path):
    # Bare-list shorthand manifest
    short = [
        {
            "name": "standup_s8",
            "output_dir": "out/standup_s8",
            "local_inputs": {"fixtures.npz": "in/fixtures.npz"},
            "commands": "echo train",
            "min_gpu_mem_gb": 4.0,
            "eval_cmd": "echo eval",
        }
    ]
    m_short = parse_pack_manifest(short, workspace_root=tmp_path)
    assert m_short.tiers == DEFAULT_TIERS
    assert len(m_short.jobs) == 1
    assert m_short.jobs[0].output_dir == tmp_path / "out/standup_s8"
    assert m_short.jobs[0].local_inputs == {"fixtures.npz": tmp_path / "in/fixtures.npz"}
    assert m_short.jobs[0].eval_cmd == "echo eval"

    # Full dict manifest loaded from JSON file
    manifest_file = tmp_path / "pack.json"
    manifest_file.write_text(
        json.dumps(
            {
                "worker": "pack_test",
                "tiers": ["G4", "L4", "T4"],
                "max_concurrent": 3,
                "mirror_root": str(tmp_path / "mirror"),
                "jobs": [
                    {
                        "name": "job-1",
                        "output_dir": "runs/j1",
                        "commands": ["echo step1", "echo step2"],
                        "min_gpu_mem_gb": 5.5,
                        "t4_min_gpu_mem_gb": 4.0,
                        "eval_cmd": ["echo eval1", "echo eval2"],
                    },
                    {
                        "name": "job_2",
                        "output_dir": "runs/j2",
                        "commands": ["echo j2"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    m = load_pack_manifest(manifest_file, workspace_root=tmp_path)
    assert m.worker == "pack_test"
    assert m.tiers == ("G4", "L4", "T4")
    assert m.max_concurrent == 3
    assert m.jobs[0].effective_vram_gb("L4") == 5.5
    assert m.jobs[0].effective_vram_gb("T4") == 4.0
    assert m.jobs[0].eval_cmd == "echo eval1\necho eval2"

    # Reject duplicate job names
    with pytest.raises(ValueError, match="Duplicate job name"):
        parse_pack_manifest(
            [
                {"name": "dup", "output_dir": "o1", "commands": ["echo 1"]},
                {"name": "dup", "output_dir": "o2", "commands": ["echo 2"]},
            ],
            workspace_root=tmp_path,
        )

    # Reject unsafe job name or input path traversal
    with pytest.raises(ValueError, match="Invalid job name"):
        parse_pack_manifest(
            [{"name": "../escape", "output_dir": "o1", "commands": ["echo 1"]}],
            workspace_root=tmp_path,
        )
    with pytest.raises(ValueError, match="unsafe path"):
        parse_pack_manifest(
            [
                {
                    "name": "ok",
                    "output_dir": "o1",
                    "commands": ["echo 1"],
                    "local_inputs": {"../secret.pt": "a.pt"},
                }
            ],
            workspace_root=tmp_path,
        )


def test_hardware_and_telemetry_parsers():
    hw = parse_vm_hardware_probe(
        "__HW_GPU__ NVIDIA L4, 23034, 22600, 434\n"
        "__HW_CPU__ 12\n"
        "__HW_RAM__ 54200 51000\n"
    )
    assert hw.gpu_name == "NVIDIA L4"
    assert hw.gpu_mem_total_gb == pytest.approx(23034 / 1024.0)
    assert hw.cpu_count == 12
    assert hw.ram_total_gb == pytest.approx(54200 / 1024.0)

    tel = parse_nvidia_smi_csv("Tesla T4, 87, 9216, 6144, 15360, 68, [N/A]", ram_avail_mb=5120.0)
    assert tel is not None
    assert tel.util_pct == 87.0
    assert tel.mem_used_gb == pytest.approx(9.0)
    assert tel.mem_free_gb == pytest.approx(6.0)
    assert tel.temp_c == 68.0
    assert tel.power_w is None
    assert tel.ram_avail_gb == pytest.approx(5.0)
    assert parse_nvidia_smi_csv("broken, line") is None

    batched = (
        "__PACK_SMI__ NVIDIA L4, 94, 10240, 12794, 23034, 62, 68.5\n"
        "__PACK_RAM__ 40960\n"
        "__PACK_JOB__ job_a 1 2 \n"
        "[UPD 0001/100] sps=42000\n"
        "[UPD 0025/100] sps=43000\n"
        "__PACK_JOB_END__ job_a\n"
        "__PACK_JOB__ job_b 0 1 0\n"
        "[DONE] ok\n"
        "__PACK_JOB_END__ job_b\n"
    )
    t_out, states = parse_batched_poll_output(batched)
    assert t_out is not None
    assert t_out.util_pct == 94.0
    assert t_out.ram_avail_mb == 40960.0
    assert states["job_a"]["alive"] is True
    assert states["job_a"]["rc"] is None
    assert len(states["job_a"]["lines"]) == 2
    assert states["job_b"]["alive"] is False
    assert states["job_b"]["rc"] == 0


def test_capacity_estimation_across_gpu_tiers():
    # T4 (15 GiB, 2 vCPU, 12.7 GiB RAM): calibrated to #232 live 1.80 GiB pickup_v3 -> capped at 2 by 2 vCPUs
    t4 = recommend_packing_capacity(15.0, cpu_count=2, ram_total_gb=12.7)
    assert t4["max_concurrent_by_profile"]["standup_v3_2048"] == 2
    assert t4["max_concurrent_by_profile"]["locomotion_v3_2048"] == 2
    assert t4["max_concurrent_by_profile"]["pickup_v3_1536"] == 2
    assert t4["max_concurrent_by_profile"]["pickup_v3_3072"] == 2

    # L4 (22.5 GiB, 12 vCPU, 53 GiB RAM): easily fits 6-8x 2048-env and 4-6x 3072-env jobs
    l4 = recommend_packing_capacity(22.5, cpu_count=12, ram_total_gb=53.0)
    assert l4["max_concurrent_by_profile"]["standup_v3_2048"] >= 6
    assert l4["max_concurrent_by_profile"]["locomotion_v3_2048"] >= 6
    assert l4["max_concurrent_by_profile"]["pickup_v3_2048"] >= 6
    assert l4["max_concurrent_by_profile"]["pickup_v3_3072"] >= 4

    # A100 40GB & G4 96GB scale up cleanly (bounded cleanly by vCPU count)
    a100 = recommend_packing_capacity(39.6, cpu_count=12, ram_total_gb=83.5)
    g4 = recommend_packing_capacity(95.0, cpu_count=16, ram_total_gb=177.0)
    assert a100["max_concurrent_by_profile"]["standup_v3_3072"] >= 8
    assert g4["max_concurrent_by_profile"]["pickup_v3_3072"] >= 12

    # Hard --max-concurrent override always clamps result
    assert estimate_max_concurrent(95.0, 2.5, cpu_count=16, ram_total_gb=177.0, max_concurrent=3) == 3


def test_scheduler_dual_vram_ram_stagger_and_slot_reuse(tmp_path):
    hw_l4 = VmHardwareInfo(
        gpu_name="NVIDIA L4",
        gpu_mem_total_mb=22.5 * 1024,
        gpu_mem_free_mb=22.0 * 1024,
        gpu_mem_used_mb=512.0,
        cpu_count=12,
        ram_total_mb=53.0 * 1024,
        ram_avail_mb=50.0 * 1024,
    )
    jobs = tuple(
        PackJob(
            name=f"j{i}",
            output_dir=tmp_path / f"out_{i}",
            commands=(f"echo {i}",),
            min_gpu_mem_gb=8.0,
            min_ram_gb=3.0,
        )
        for i in range(4)
    )
    manifest = PackManifest(
        jobs=jobs,
        vram_reserve_gb=2.5,  # usable = 20.0 GB -> fits 2 x 8.0 GB = 16.0 GB (not 3 x 8.0 = 24.0 GB)
        live_vram_headroom_gb=1.5,
        launch_stagger_s=10.0,
    )
    sched = PackScheduler(manifest, hw_l4, active_tier="L4")
    assert sched.effective_max_concurrent == 2

    # t=0: admits ONLY j0 because launch_stagger_s=10.0
    w0 = sched.select_launchable(now=0.0, live_telemetry=None)
    assert [j.name for j in w0] == ["j0"]
    assert sched.running["j0"].slot == 0

    # t=5: still within stagger window -> admits nothing
    assert sched.select_launchable(now=5.0, live_telemetry=None) == []
    assert sched.stagger_wait_s(5.0) == pytest.approx(5.0)

    # t=12: live nvidia-smi temporarily reports only 7.0 GB free (< 8.0 + 1.5 headroom) -> blocked!
    tight_smi = GpuTelemetry(
        timestamp_utc="2026-12-18T00:00:12Z",
        gpu_name="NVIDIA L4",
        util_pct=90.0,
        mem_used_mb=15.5 * 1024,
        mem_free_mb=7.0 * 1024,
        mem_total_mb=22.5 * 1024,
        ram_avail_mb=40.0 * 1024,
    )
    assert sched.select_launchable(now=12.0, live_telemetry=tight_smi) == []

    # t=15: live free VRAM recovers to 14.0 GB -> admits j1 in slot 1!
    healthy_smi = GpuTelemetry(
        timestamp_utc="2026-12-18T00:00:15Z",
        gpu_name="NVIDIA L4",
        util_pct=65.0,
        mem_used_mb=8.5 * 1024,
        mem_free_mb=14.0 * 1024,
        mem_total_mb=22.5 * 1024,
        ram_avail_mb=40.0 * 1024,
    )
    w1 = sched.select_launchable(now=15.0, live_telemetry=healthy_smi)
    assert [j.name for j in w1] == ["j1"]
    assert sched.running["j1"].slot == 1

    # t=30: booked VRAM is 16.0/20.0 GB -> j2 (8.0 GB) cannot be double-booked even if live SMI shows 14 GB free!
    assert sched.select_launchable(now=30.0, live_telemetry=healthy_smi) == []

    # Complete j0 (slot 0) -> j2 reuses slot 0 (reusing compiled Warp cache!)
    sched.mark_finished("j0", {"status": "ok", "remote_rc": 0})
    w2 = sched.select_launchable(now=31.0, live_telemetry=healthy_smi)
    assert [j.name for j in w2] == ["j2"]
    assert sched.running["j2"].slot == 0


def test_scheduler_strict_vram_skips_impossible_job_without_deadlock(tmp_path):
    hw_t4 = VmHardwareInfo("Tesla T4", 15 * 1024, 14.5 * 1024, 512, 2, 12.7 * 1024, 11 * 1024)
    manifest = PackManifest(
        jobs=(
            PackJob(name="huge", output_dir=tmp_path / "h", commands=("echo h",), min_gpu_mem_gb=20.0),
            PackJob(name="small", output_dir=tmp_path / "s", commands=("echo s",), min_gpu_mem_gb=4.0),
        ),
        vram_reserve_gb=2.0,
        strict_vram=True,
        launch_stagger_s=0.0,
    )
    sched = PackScheduler(manifest, hw_t4, active_tier="T4")
    launched = sched.select_launchable(now=0.0)
    assert [j.name for j in launched] == ["small"]
    assert "huge" in sched.skipped
    assert sched.skipped["huge"]["status"] == "skipped_vram"


def test_build_job_run_script_pure_lf_isolation_and_eval_cmd(tmp_path):
    hw = VmHardwareInfo("NVIDIA L4", 23034, 22600, 434, 12, 54000, 50000)
    job = PackJob(
        name="standup_s8",
        output_dir=tmp_path / "out",
        commands=('"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.standup.train --output "$V3_OUT"',),
        eval_cmd='"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.standup.eval --onnx "$V3_OUT/actor.onnx"',
    )
    script = build_job_run_script(
        job,
        remote_pythonpath="/content/sai_lab:/content/sai_lab/overlays/goose_source007_plane315_001",
        active_tier="L4",
        hw=hw,
        slot=1,
        max_concurrent=3,
        enable_egl=True,
    )
    assert "\r" not in script
    assert f"export V3_OUT={DEFAULT_REMOTE_OUT_ROOT}/standup_s8" in script
    assert f"export V3_IN={DEFAULT_REMOTE_IN_ROOT}/standup_s8" in script
    assert "export XDG_CACHE_HOME=/content/v3_pack_cache/slot_1" in script
    assert "export WARP_CACHE_PATH=/content/v3_pack_cache/slot_1/warp" in script
    assert "export V3_PACK_EVAL_WORKERS=4" in script
    assert "export MUJOCO_GL=egl" in script
    assert "[PACK-EVAL] starting eval_cmd for standup_s8" in script
    assert "mv -f /content/v3_out/standup_s8/rc.txt.tmp /content/v3_out/standup_s8/rc.txt" in script

    # Syntax-check generated script with real bash on POSIX/WSL2
    if os.name == "posix":
        proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr


def test_mirror_directory_and_resolve_mirror_output_dir(tmp_path):
    ws = tmp_path / "wsl_repo"
    mirror = tmp_path / "win_mirror"
    job_out = ws / "artifacts/standup/s8"
    job_out.mkdir(parents=True)
    (job_out / "eval.json").write_text('{"ok": true}\n', encoding="utf-8")
    (job_out / "videos").mkdir()
    (job_out / "videos/demo.mp4").write_bytes(b"mp4bytes")

    m_dst = resolve_mirror_output_dir(job_out, mirror_root=mirror, workspace_root=ws)
    assert m_dst == mirror / "artifacts/standup/s8"
    assert m_dst is not None

    n1 = mirror_directory(job_out, m_dst)
    assert n1 == 2
    assert (m_dst / "eval.json").read_text(encoding="utf-8") == '{"ok": true}\n'
    assert (m_dst / "videos/demo.mp4").read_bytes() == b"mp4bytes"

    # Second call skips already-identical files and preserves unrelated files
    (m_dst / "extra_note.txt").write_text("keep", encoding="utf-8")
    n2 = mirror_directory(job_out, m_dst)
    assert n2 == 0
    assert (m_dst / "extra_note.txt").read_text(encoding="utf-8") == "keep"


def test_run_colab_pack_end_to_end_mocked_single_vm_multi_job(tmp_path):
    ws = tmp_path / "ws"
    mirror = tmp_path / "mirror"
    in_a = ws / "inputs/fix.npz"
    in_b = ws / "inputs/bc.pt"
    in_a.parent.mkdir(parents=True)
    in_a.write_bytes(b"npz")
    in_b.write_bytes(b"pt")

    manifest = PackManifest(
        worker="pack_e2e",
        tiers=("G4", "H100", "A100", "L4", "T4"),
        max_concurrent=2,
        poll_s=0.01,
        launch_stagger_s=0.0,
        vram_reserve_gb=2.0,
        mirror_root=mirror,
        jobs=(
            PackJob(
                name="standup_s8",
                output_dir=ws / "out/standup_s8",
                local_inputs={"standup_fixtures_v3.npz": in_a},
                commands=("echo standup",),
                min_gpu_mem_gb=4.0,
                eval_cmd="echo eval_standup",
            ),
            PackJob(
                name="loco_s7",
                output_dir=ws / "out/loco_s7",
                local_inputs={"init_weights.pt": in_b},
                commands=("echo loco",),
                min_gpu_mem_gb=4.5,
            ),
            PackJob(
                name="pickup_s5",
                output_dir=ws / "out/pickup_s5",
                commands=("echo pickup",),
                min_gpu_mem_gb=5.0,
            ),
        ),
    )

    events: dict[str, list] = {
        "starts": [],
        "stops": [],
        "rsync_up": [],
        "rsync_down": [],
        "launches": [],
    }
    remote_ticks: dict[str, int] = {}

    class FakeSession:
        def __init__(self, worker, *, tiers, assign_timeout_s, high_mem):
            self.worker = worker
            self.session = f"goose-{worker}"
            self.tiers = tiers
            self.assign_timeout_s = assign_timeout_s
            self.high_mem = high_mem
            self.active_tier = None
            self.usage_before = {"balance_cu": 2580.0}
            self.config_path = tmp_path / f"colab_{worker}.json"

        def start(self):
            events["starts"].append((self.worker, self.tiers))
            self.active_tier = "L4"
            return self

        def stop(self):
            events["stops"].append(self.session)
            return {"stopped": True, "cu_spent": 0.42}

        def rsync_to_remote(self, local_src, remote_dst, **kwargs):
            # Capture staged per-job input layout before cleanup
            staged = sorted(
                str(p.relative_to(local_src)).replace("\\", "/")
                for p in Path(local_src).rglob("*")
                if p.is_file() or p.is_symlink()
            )
            events["rsync_up"].append((remote_dst, staged))

    def fake_launch(sess, st, run_sh):
        events["launches"].append((st.job.name, st.slot, st.remote_out, st.remote_in))
        remote_ticks[st.job.name] = 0
        st.pid = 1000 + len(events["launches"])
        return st.pid

    def fake_poll(sess, running):
        states = {}
        for name in list(running):
            remote_ticks[name] += 1
            # standup finishes on tick 1, loco on tick 2, pickup on tick 1 after launch
            done_at = 2 if name == "loco_s7" else 1
            if remote_ticks[name] >= done_at:
                states[name] = {"alive": False, "total_lines": 2, "rc": 0, "lines": [f"{name} finished"]}
            else:
                states[name] = {"alive": True, "total_lines": 1, "rc": None, "lines": [f"{name} running"]}
        tel = GpuTelemetry(
            timestamp_utc="2026-12-18T00:10:00Z",
            gpu_name="NVIDIA L4",
            util_pct=92.0,
            mem_used_mb=9728.0,
            mem_free_mb=13306.0,
            mem_total_mb=23034.0,
            ram_avail_mb=42000.0,
        )
        return tel, states

    def fake_rsync_from_remote(sess, remote_src, local_dst, **kwargs):
        events["rsync_down"].append((remote_src, str(local_dst), kwargs.get("includes", ())))
        dst = Path(local_dst)
        dst.mkdir(parents=True, exist_ok=True)
        if kwargs.get("includes"):
            (dst / "resume.pt").write_bytes(b"ckpt")
        else:
            (dst / "summary.json").write_text(json.dumps({"remote_src": remote_src}), encoding="utf-8")

    hw_l4 = VmHardwareInfo("NVIDIA L4", 23034, 22600, 434, 12, 54000, 50000)
    summary_file = tmp_path / "pack_summary.json"

    with (
        patch.object(colab_pack, "wait_for_colab_slot", return_value={"count": 0}),
        patch.object(colab_pack, "ColabSession", FakeSession),
        patch.object(colab_pack, "probe_vm_hardware", return_value=hw_l4) as m_hw,
        patch.object(colab_pack, "bootstrap_remote_venv", return_value={"python": "3.12.3"}) as m_boot,
        patch.object(colab_pack, "ensure_remote_media_deps") as m_egl,
        patch.object(colab_pack, "sync_payload", return_value={"remote_pythonpath": "/content/sai_lab"}) as m_sync,
        patch.object(colab_pack, "launch_remote_job", side_effect=fake_launch),
        patch.object(colab_pack, "poll_remote_pack", side_effect=fake_poll),
        patch.object(colab_pack, "rsync_from_remote", side_effect=fake_rsync_from_remote),
        patch.object(colab_pack, "colab_sessions", return_value={"count": 0}),
        patch.object(colab_pack, "colab_usage", return_value={"balance_cu": 2579.58}),
    ):
        res = run_colab_pack(manifest, repo_dir=ws, summary_out=summary_file)

    # One-shot VM & bootstrap invariants
    assert len(events["starts"]) == 1
    assert events["starts"][0] == ("pack_e2e", ("G4", "H100", "A100", "L4", "T4"))
    assert events["stops"] == ["goose-pack_e2e"]
    assert res["stop_all_sessions"] is False
    assert m_hw.call_count == 1
    assert m_boot.call_count == 1
    assert m_egl.call_count == 1
    assert m_sync.call_count == 1

    # Isolated /content/v3_in/<job>/ synced once
    assert len(events["rsync_up"]) == 1
    assert events["rsync_up"][0] == (
        DEFAULT_REMOTE_IN_ROOT,
        ["loco_s7/init_weights.pt", "standup_s8/standup_fixtures_v3.npz"],
    )

    # Wave 1 ran standup_s8 (slot 0) + loco_s7 (slot 1); pickup_s5 reclaimed slot 0 after standup_s8 completed
    assert [(n, s) for n, s, _, _ in events["launches"]] == [
        ("standup_s8", 0),
        ("loco_s7", 1),
        ("pickup_s5", 0),
    ]
    assert res["all_jobs_ok"] is True
    assert res["tier"] == "L4"
    assert res["telemetry"]["peak_gpu_util_pct"] == 92.0
    assert res["telemetry"]["peak_mem_used_gb"] == pytest.approx(9.5)
    assert summary_file.is_file()

    # Each job downloaded to its own output_dir AND mirrored to companion mirror_root
    for name in ("standup_s8", "loco_s7", "pickup_s5"):
        assert (ws / "out" / name / "summary.json").is_file()
        assert (ws / "out" / name / "resume.pt").is_file()
        assert (mirror / "out" / name / "summary.json").is_file()
        assert (mirror / "out" / name / "resume.pt").is_file()
        assert res["jobs"][name]["status"] == "ok"
        assert res["jobs"][name]["mirrored_files"] == 2


def test_run_colab_pack_missing_input_fails_before_allocating_vm(tmp_path):
    manifest = PackManifest(
        worker="failfast",
        jobs=(
            PackJob(
                name="bad",
                output_dir=tmp_path / "out",
                local_inputs={"weights.pt": tmp_path / "does_not_exist.pt"},
                commands=("echo hi",),
            ),
        ),
    )
    with patch.object(colab_pack, "wait_for_colab_slot") as m_wait:
        with pytest.raises(FileNotFoundError, match="Missing local input"):
            run_colab_pack(manifest, repo_dir=tmp_path)
    assert m_wait.call_count == 0


def test_run_colab_pack_failure_isolation_and_timeout_partial_download(tmp_path):
    ws = tmp_path / "ws"
    manifest = PackManifest(
        worker="fail_iso",
        max_concurrent=2,
        poll_s=0.01,
        launch_stagger_s=0.0,
        download_checkpoints=False,
        jobs=(
            PackJob(name="ok_job", output_dir=ws / "ok", commands=("echo ok",), min_gpu_mem_gb=4.0),
            PackJob(name="bad_job", output_dir=ws / "bad", commands=("exit 2",), min_gpu_mem_gb=4.0),
        ),
    )
    stopped = []

    class FakeSess:
        def __init__(self, worker, **kwargs):
            self.session = f"goose-{worker}"
            self.active_tier = "T4"
            self.usage_before = {"balance_cu": 100.0}
            self.config_path = tmp_path / "cfg.json"

        def start(self):
            return self

        def stop(self):
            stopped.append(self.session)
            return {"stopped": True, "cu_spent": 0.1}

    def fake_poll(sess, running):
        return None, {
            "ok_job": {"alive": False, "total_lines": 1, "rc": 0, "lines": ["ok"]},
            "bad_job": {"alive": False, "total_lines": 1, "rc": 2, "lines": ["oom"]},
        }

    def fake_dl(sess, remote_src, local_dst, **kwargs):
        Path(local_dst).mkdir(parents=True, exist_ok=True)
        (Path(local_dst) / "stdout.log").write_text(remote_src, encoding="utf-8")

    hw_t4 = VmHardwareInfo("Tesla T4", 15360, 14800, 560, 2, 13000, 11000)
    with (
        patch.object(colab_pack, "wait_for_colab_slot", return_value={"count": 0}),
        patch.object(colab_pack, "ColabSession", FakeSess),
        patch.object(colab_pack, "probe_vm_hardware", return_value=hw_t4),
        patch.object(colab_pack, "bootstrap_remote_venv", return_value={}),
        patch.object(colab_pack, "ensure_remote_media_deps"),
        patch.object(colab_pack, "sync_payload", return_value={"remote_pythonpath": "/content/sai_lab"}),
        patch.object(colab_pack, "launch_remote_job", return_value=42),
        patch.object(colab_pack, "poll_remote_pack", side_effect=fake_poll),
        patch.object(colab_pack, "rsync_from_remote", side_effect=fake_dl),
        patch.object(colab_pack, "colab_sessions", return_value={"count": 0}),
        patch.object(colab_pack, "colab_usage", return_value={"balance_cu": 99.9}),
    ):
        res = run_colab_pack(manifest, repo_dir=ws)

    assert stopped == ["goose-fail_iso"]
    assert res["all_jobs_ok"] is False
    assert res["jobs"]["ok_job"]["status"] == "ok"
    assert res["jobs"]["bad_job"]["status"] == "failed"
    assert res["jobs"]["bad_job"]["remote_rc"] == 2
    assert (ws / "ok/stdout.log").is_file()
    assert (ws / "bad/stdout.log").is_file()


def test_run_colab_pack_timeout_downloads_partial_and_stops_vm(tmp_path):
    ws = tmp_path / "ws"
    manifest = PackManifest(
        worker="tmo_test",
        max_concurrent=1,
        max_runtime_s=0.05,
        poll_s=0.06,
        launch_stagger_s=0.0,
        download_checkpoints=False,
        jobs=(
            PackJob(name="running_job", output_dir=ws / "r", commands=("sleep 999",), min_gpu_mem_gb=4.0),
            PackJob(name="queued_job", output_dir=ws / "q", commands=("echo q",), min_gpu_mem_gb=4.0),
        ),
    )
    stopped = []

    class FakeSess:
        def __init__(self, worker, **kwargs):
            self.session = f"goose-{worker}"
            self.active_tier = "T4"
            self.usage_before = {"balance_cu": 50.0}
            self.config_path = tmp_path / "cfg_tmo.json"

        def start(self):
            return self

        def stop(self):
            stopped.append(self.session)
            return {"stopped": True, "cu_spent": 0.05}

    def fake_poll(sess, running):
        return None, {"running_job": {"alive": True, "total_lines": 1, "rc": None, "lines": ["working..."]}}

    def fake_dl(sess, remote_src, local_dst, **kwargs):
        Path(local_dst).mkdir(parents=True, exist_ok=True)
        (Path(local_dst) / "partial.json").write_text('{"partial": true}\n', encoding="utf-8")

    hw_t4 = VmHardwareInfo("Tesla T4", 15360, 14800, 560, 2, 13000, 11000)
    with (
        patch.object(colab_pack, "wait_for_colab_slot", return_value={"count": 0}),
        patch.object(colab_pack, "ColabSession", FakeSess),
        patch.object(colab_pack, "probe_vm_hardware", return_value=hw_t4),
        patch.object(colab_pack, "bootstrap_remote_venv", return_value={}),
        patch.object(colab_pack, "ensure_remote_media_deps"),
        patch.object(colab_pack, "sync_payload", return_value={"remote_pythonpath": "/content/sai_lab"}),
        patch.object(colab_pack, "launch_remote_job", return_value=99),
        patch.object(colab_pack, "poll_remote_pack", side_effect=fake_poll),
        patch.object(colab_pack, "rsync_from_remote", side_effect=fake_dl),
        patch.object(colab_pack, "colab_sessions", return_value={"count": 0}),
        patch.object(colab_pack, "colab_usage", return_value={"balance_cu": 49.95}),
    ):
        res = run_colab_pack(manifest, repo_dir=ws)

    assert stopped == ["goose-tmo_test"]
    assert res["timed_out"] is True
    assert res["all_jobs_ok"] is False
    assert res["jobs"]["running_job"]["status"] == "timeout"
    assert res["jobs"]["queued_job"]["status"] == "timeout_unstarted"
    assert (ws / "r/partial.json").is_file()


def test_dry_run_and_cli_capacity_table(tmp_path, capsys):
    manifest_file = tmp_path / "m.json"
    manifest_file.write_text(
        json.dumps(
            {
                "worker": "cli_test",
                "jobs": [
                    {"name": "standup", "output_dir": str(tmp_path / "s"), "commands": ["echo s"], "min_gpu_mem_gb": 4.0},
                    {"name": "loco", "output_dir": str(tmp_path / "l"), "commands": ["echo l"], "min_gpu_mem_gb": 4.5},
                    {"name": "pickup", "output_dir": str(tmp_path / "p"), "commands": ["echo p"], "min_gpu_mem_gb": 5.8},
                ],
            }
        ),
        encoding="utf-8",
    )

    # Dry run on L4 (22.5 GB, reserve 2.0 -> 20.5 usable): all 3 fit in 1 wave! (4.0 + 4.5 + 5.8 = 14.3 GB)
    pack_main(["--manifest", str(manifest_file), "--dry-run-plan", "--gpu-mem-gb", "22.5", "--sim-tier", "L4"])
    plan_l4 = json.loads(capsys.readouterr().out)
    assert plan_l4["wave_count"] == 1
    assert len(plan_l4["waves"][0]) == 3

    # Dry run on T4 (15.0 GB, 2 vCPUs, 12.7 GB RAM): wave 1 runs 2 jobs, wave 2 runs 3rd job
    plan_t4 = dry_run_pack_plan(
        load_pack_manifest(manifest_file, workspace_root=tmp_path),
        gpu_mem_gb=15.0,
        cpu_count=2,
        ram_total_gb=12.7,
        tier="T4",
        workspace_root=tmp_path,
    )
    assert plan_t4["effective_max_concurrent"] == 2
    assert plan_t4["wave_count"] == 2

    # Capacity table CLI prints JSON cleanly
    pack_main(["--print-capacity-table"])
    cap_tbl = json.loads(capsys.readouterr().out)
    assert "standup_v3_2048" in cap_tbl["task_profiles"]
    assert "G4" in cap_tbl["tier_profiles"]
    assert "L4" in cap_tbl["recommendations"]


def test_stage_pack_inputs_copies_or_links_per_job(tmp_path):
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("alpha", encoding="utf-8")
    f2.write_text("beta", encoding="utf-8")
    stage = tmp_path / "stage"
    jobs = (
        PackJob(name="j1", output_dir=tmp_path / "o1", local_inputs={"sub/a.txt": f1}, commands=("echo 1",)),
        PackJob(name="j2", output_dir=tmp_path / "o2", local_inputs={"b.txt": f2}, commands=("echo 2",)),
    )
    assert stage_pack_inputs(jobs, stage) is True
    assert (stage / "j1/sub/a.txt").read_text(encoding="utf-8") == "alpha"
    assert (stage / "j2/b.txt").read_text(encoding="utf-8") == "beta"
