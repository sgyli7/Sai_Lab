"""Unit and smoke tests for PickupTask, symmetry, action mapping, and PPO export."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ...policy import BEAK_AXIS, MODES, N_JOINTS
from ..common.abi import NON_CYCLIC_CLOCK, V2_OBS_DIM, export_v2_onnx
from ..common.ppo_loop import PPOConfig, run_ppo_loop
from .task import PickupTask, pickup_symmetry_fn


def _skip_if_no_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for PickupTask GPU tests")


def test_pickup_symmetry_involution_and_command_mirror():
    """Verify pickup_symmetry_fn is an exact involution across actor obs, privileged obs, and actions."""
    from tensordict import TensorDict

    rng = np.random.default_rng(7)
    actor = torch.from_numpy(rng.normal(size=(8, V2_OBS_DIM)).astype(np.float32))
    priv = torch.from_numpy(rng.normal(size=(8, 41)).astype(np.float32))
    actions = torch.from_numpy(rng.normal(size=(8, N_JOINTS)).astype(np.float32))
    obs = TensorDict({"actor": actor, "privileged": priv}, batch_size=[8])

    obs2, act2 = pickup_symmetry_fn(None, obs, actions)
    assert obs2["actor"].shape == (16, V2_OBS_DIM)
    assert obs2["privileged"].shape == (16, 41)
    assert act2.shape == (16, N_JOINTS)

    mir_obs = TensorDict({"actor": obs2["actor"][8:], "privileged": obs2["privileged"][8:]}, batch_size=[8])
    obs4, act4 = pickup_symmetry_fn(None, mir_obs, act2[8:])
    torch.testing.assert_close(obs4["actor"][8:], actor, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(obs4["privileged"][8:], priv, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(act4[8:], actions, atol=1e-6, rtol=0.0)

    # Verify beak axis is kept identically and neck_yaw/head_roll negate
    assert float((act2[8:, BEAK_AXIS] - actions[:, BEAK_AXIS]).abs().max()) == 0.0
    assert float((act2[8:, 0] + actions[:, 0]).abs().max()) == 0.0
    assert float((act2[8:, 4] + actions[:, 4]).abs().max()) == 0.0


def test_pickup_task_curriculum_step_and_onnx_export(tmp_path):
    """Run PickupTask across all 3 cargo kinds + curriculum stages and verify V2 ONNX export."""
    _skip_if_no_cuda()
    import onnxruntime as ort

    task = PickupTask(num_envs=24, device="cuda:0", cf_implicit_beak_kd=True, seed=11)
    try:
        obs0 = task.observe()
        assert obs0["actor"].shape == (24, V2_OBS_DIM)
        assert obs0["privileged"].shape == (24, 41)
        assert torch.all(obs0["actor"][:, -2:] == torch.tensor(NON_CYCLIC_CLOCK, device="cuda:0"))

        # Step a few neutral actions across early curriculum stages
        zero_act = torch.zeros((24, N_JOINTS), device="cuda:0", dtype=torch.float32)
        for _ in range(10):
            obs, term, rew, done, tout, stats = task.step(zero_act)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["privileged"]).all()
            assert torch.isfinite(rew).all()
            assert int(stats["overflow"].sum().item()) == 0

        # Snapshot/restore roundtrip
        snap = task.snapshot()
        task.step(zero_act)
        task.restore(snap)
        torch.testing.assert_close(task.observe()["actor"], obs["actor"])

        # Short 2-update PPO loop smoke + V2 ONNX export verification
        cfg = PPOConfig(
            total_updates=2,
            horizon=4,
            seed=11,
            device="cuda:0",
            skill="pickup",
            phase_hz=0.0,
            hidden_dims=(64, 64),
            num_learning_epochs=1,
            num_mini_batches=2,
            checkpoint_interval=2,
            export_interval=2,
            watchdog_enabled=False,
        )
        res = run_ppo_loop(
            task,
            task.action_map,
            tmp_path,
            cfg,
            symmetry_cfg={"data_augmentation_func": pickup_symmetry_fn, "use_data_augmentation": True, "use_mirror_loss": False},
        )
        assert res["last_update"] == 2
        onnx_path = tmp_path / "actor.onnx"
        assert onnx_path.is_file()
        assert (tmp_path / "policy.json").is_file()

        # Confirm quiet beak in stand/velocity vs active beak in transport
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        sample = obs["actor"][:3].detach().cpu().numpy().copy()
        sample[:, 240:264] = 0.0
        sample[0, 240 + MODES.index("stand")] = 1.0
        sample[1, 240 + MODES.index("velocity")] = 1.0
        sample[2, 240 + MODES.index("transport")] = 1.0
        out = sess.run(["targets"], {"obs": sample})[0]
        assert out.shape == (3, N_JOINTS)
        assert float(out[0, BEAK_AXIS]) == 0.0 and float(out[1, BEAK_AXIS]) == 0.0
        assert -0.65 - 1e-6 <= float(out[2, BEAK_AXIS]) <= 1e-6
    finally:
        task.world.close()
