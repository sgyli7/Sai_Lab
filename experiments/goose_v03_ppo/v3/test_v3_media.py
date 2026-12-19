"""Regression tests for `v3/common/media_v3.py` deterministic tile-seed rendering parity."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.goose_v03_ppo.v3.common import media_v3
from experiments.goose_v03_ppo.v3.common.media_v3 import build_v3_render_model, render_v3_dual_view
from experiments.goose_v03_ppo.v3.terrain_arena import V3CPUTerrainWorld


def test_media_v3_seed_signature_and_rough_cobbles_geom_parity() -> None:
    sig = inspect.signature(render_v3_dual_view)
    assert "seed" in sig.parameters
    assert sig.parameters["seed"].default == 17

    # Eval world at seed=9001 vs render model at seed=9001 MUST match bit-exactly on rough_cobbles
    world_9001 = V3CPUTerrainWorld(mass="heavy", tile_id="rough_cobbles", hot=False, arena=False, seed=9001)
    render_9001 = build_v3_render_model(mass="heavy", tile_id="rough_cobbles", seed=9001)
    render_17 = build_v3_render_model(mass="heavy", tile_id="rough_cobbles", seed=17)

    assert render_9001.ngeom == world_9001.model.ngeom
    np.testing.assert_allclose(render_9001.geom_pos, world_9001.model.geom_pos, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(render_9001.geom_quat, world_9001.model.geom_quat, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(render_9001.geom_size, world_9001.model.geom_size, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(render_9001.mesh_vert, world_9001.model.mesh_vert, atol=0.0, rtol=0.0)

    # Confirm the old seed=17 mismatch genuinely differed on rough_cobbles geom heights/meshes (> 2 cm!)
    pos_diff = float(np.max(np.abs(render_9001.geom_pos - render_17.geom_pos)))
    vert_diff = float(np.max(np.abs(render_9001.mesh_vert - render_17.mesh_vert)))
    assert max(pos_diff, vert_diff) > 0.02, f"Expected seed=17 vs 9001 rough_cobbles mismatch > 2 cm, got {pos_diff}, {vert_diff}"


def test_render_v3_dual_view_forwards_seed_and_records_receipt(tmp_path: Path) -> None:
    world_9001 = V3CPUTerrainWorld(mass="heavy", tile_id="rough_cobbles", hot=False, arena=False, seed=9001)
    trace_p = tmp_path / "trace.npz"
    out_mp4 = tmp_path / "out.mp4"
    q = np.stack([world_9001.data.qpos.astype(np.float32)] * 3, axis=0)
    np.savez(
        trace_p,
        time=np.array([0.0, 0.02, 0.04], dtype=np.float32),
        qpos=q,
        up_z=np.ones(3, dtype=np.float32),
        com_above_floor=np.full(3, 0.32, dtype=np.float32),
        head_beak_force_n=np.zeros(3, dtype=np.float32),
        rom_excess_all18=np.zeros(3, dtype=np.float32),
        mode_id=np.ones(3, dtype=np.int32),
    )

    captured: dict[str, object] = {}
    orig_build = media_v3.build_v3_tile_model

    def _spy_build(*args, **kwargs):
        captured["kwargs"] = dict(kwargs)
        model, layout = orig_build(*args, **kwargs)
        captured["geom_pos"] = model.geom_pos.copy()
        captured["mesh_vert"] = model.mesh_vert.copy()
        return model, layout

    class _FakeRenderer:
        def __init__(self, model, height: int, width: int) -> None:
            self.h = height
            self.w = width

        def update_scene(self, data, camera=None, scene_option=None) -> None:
            del data, camera, scene_option

        def render(self) -> np.ndarray:
            return np.zeros((self.h, self.w, 3), dtype=np.uint8)

        def close(self) -> None:
            pass

    class _FakeStdin:
        def write(self, data: bytes) -> int:
            return len(data)

        def close(self) -> None:
            pass

    class _FakeProc:
        def __init__(self, cmd, stdin=None) -> None:
            del cmd, stdin
            self.stdin = _FakeStdin()
            self._done = False

        def wait(self) -> int:
            self._done = True
            return 0

        def poll(self):
            return 0 if self._done else None

        def kill(self) -> None:
            self._done = True

    with (
        patch.object(media_v3, "build_v3_tile_model", side_effect=_spy_build),
        patch.object(media_v3.mujoco, "Renderer", _FakeRenderer),
        patch.object(media_v3.subprocess, "Popen", _FakeProc),
    ):
        res = render_v3_dual_view(
            trace_p,
            out_mp4,
            mass="heavy",
            tile_id="rough_cobbles",
            sensor_mode="perceptive",
            label="Test",
            status_tag="PASS",
            width=128,
            height=128,
            fps=25,
            seed=9001,
        )

    assert res == out_mp4
    assert captured["kwargs"]["seed"] == 9001
    np.testing.assert_allclose(captured["geom_pos"], world_9001.model.geom_pos, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(captured["mesh_vert"], world_9001.model.mesh_vert, atol=0.0, rtol=0.0)
    receipt = json.loads(out_mp4.with_suffix(".json").read_text(encoding="utf-8"))
    assert receipt["seed"] == 9001
    assert receipt["tile_id"] == "rough_cobbles"
    assert receipt["mass"] == "heavy"
