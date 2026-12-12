"""CPU unit tests for v2/standup/polish_ppo and colab_polish contract."""

from __future__ import annotations

import torch

from experiments.goose_v03_ppo.v2.common.ppo_loop import PPOConfig, build_v2_ppo
from experiments.goose_v03_ppo.v2.standup import colab_polish, polish_ppo
from experiments.goose_v03_ppo.plant import NativeWorld


def test_compute_rom_step_uses_qpos_adr_mapping() -> None:
    """Verify qadr17 maps actuator 6 (right_hip_yaw) to qpos[15], skipping 4-bar qpos[12,14]."""
    world = NativeWorld("light", hot=False)
    qadr = torch.as_tensor(world.spec.qpos_adr, dtype=torch.long)
    qadr17 = qadr[polish_ppo.NON_BEAK_ACT_IDX]
    lo17 = torch.as_tensor(world.spec.hard_ranges[polish_ppo.NON_BEAK_ACT_IDX, 0], dtype=torch.float32)
    hi17 = torch.as_tensor(world.spec.hard_ranges[polish_ppo.NON_BEAK_ACT_IDX, 1], dtype=torch.float32)

    q_stand = torch.as_tensor(world.spec.stand, dtype=torch.float32)[None, :]
    act, jam, eff, ex = polish_ppo.compute_rom_step(q_stand, qadr17, lo17, hi17, torch.zeros((1, 17)))
    assert float(act.max()) == 0.0
    assert float(jam.max()) == 0.0
    assert float(eff.max()) == 0.0
    assert float(ex.max()) == 0.0

    # Inject large value on 4-bar / beak qpos[13] (-1.45): must NOT leak into non-beak ROM
    q_beak = q_stand.clone()
    q_beak[0, 13] = -1.45
    act_b, jam_b, _, _ = polish_ppo.compute_rom_step(q_beak, qadr17, lo17, hi17, torch.zeros((1, 17)))
    assert float(act_b.max()) == 0.0
    assert float(jam_b.max()) == 0.0

    # Active excess on right_hip_yaw (qadr[6] == 15) must map to slot 5 of 17-joint vector
    q_rhy = q_stand.clone()
    q_rhy[0, 15] = float(hi17[5]) + 0.015
    act_r, jam_r, eff_r, _ = polish_ppo.compute_rom_step(q_rhy, qadr17, lo17, hi17, torch.zeros((1, 17)))
    assert abs(float(act_r[0]) - 0.015) < 1e-5
    assert abs(float(eff_r[0, 5]) - 0.015) < 1e-5
    assert float(jam_r[0]) > 0.013


def test_compute_rom_step_jammed_tolerance() -> None:
    """Verify jammed joints (init > 0.001) get +0.002 tolerance before reporting worsened."""
    lo17 = torch.full((1, 17), -0.5, dtype=torch.float32)
    hi17 = torch.full((1, 17), 0.5, dtype=torch.float32)
    qadr17 = torch.arange(7, 24, dtype=torch.long)
    init_raw17 = torch.zeros((1, 17), dtype=torch.float32)
    init_raw17[0, 0] = 0.005  # neck_yaw passively jammed +0.005

    q = torch.zeros((1, 24), dtype=torch.float32)
    q[0, 7] = 0.5065  # +0.0015 worse than init (<= +0.002 allowed)
    act, jam, _, _ = polish_ppo.compute_rom_step(q, qadr17, lo17[0], hi17[0], init_raw17)
    assert float(act[0]) == 0.0
    assert float(jam[0]) == 0.0

    q[0, 7] = 0.5080  # +0.0030 worse (> +0.002)
    act2, jam2, _, _ = polish_ppo.compute_rom_step(q, qadr17, lo17[0], hi17[0], init_raw17)
    assert float(act2[0]) == 0.0
    assert abs(float(jam2[0]) - 0.0010) < 1e-5


def test_get_world_state_reads_boundary_fields_not_stale_group_data() -> None:
    """Ensure get_world_state reads FastWorld boundary tensors directly."""
    class _DummyGroupData:
        xmat = torch.ones((2, 22, 3, 3))
        subtree_com = torch.ones((2, 22, 3))

    class _DummyGroup:
        data = _DummyGroupData()

    class _DummyWorld:
        num_envs = 2
        groups = [_DummyGroup()]
        qpos = torch.zeros((2, 27))
        qvel = torch.zeros((2, 26))
        torso_rot = torch.tensor([[[0, 0, -1], [0, 1, 0], [0.2, -0.3, -0.1]],
                                  [[1, 0, 0], [0, 1, 0], [0.4, 0.1, 0.9]]], dtype=torch.float32)
        torso_com = torch.tensor([[0.0, 0.0, 0.12], [0.0, 0.0, 0.30]], dtype=torch.float32)
        torso_xipos_z = torch.full((2, 4), 0.11)
        head_bill_force = torch.tensor([[0.0, 2.0, 6.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
        self_pen = torch.tensor([[0.0, -0.002, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])

    st = polish_ppo.get_world_state(_DummyWorld(), None)  # type: ignore[arg-type]
    assert torch.allclose(st["up"], torch.tensor([-0.1, 0.9]))
    assert torch.allclose(st["fwd_z"], torch.tensor([0.2, 0.4]))
    assert torch.allclose(st["com_z"], torch.tensor([0.12, 0.30]))
    assert float(st["hb"][0]) == 6.0
    assert abs(float(st["sp_min"][0]) + 0.002) < 1e-6


def test_critic_mlp_reset_preserves_321d_normalizer_and_cli() -> None:
    """Verify PPOConfig + critic MLP reset preserves 321-D obs_normalizer & colab_polish CLI parses cleanly."""
    from tensordict import TensorDict

    cfg = PPOConfig(
        total_updates=20, horizon=8, seed=17, device="cpu", skill="standup", phase_hz=0.0,
        hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
        init_std=0.05, min_std=0.05, max_std=0.12, num_learning_epochs=2, num_mini_batches=2,
    )
    obs = TensorDict({"actor": torch.zeros(4, 266), "privileged": torch.zeros(4, 55)}, batch_size=[4])
    ppo = build_v2_ppo(None, cfg, sample_obs=obs)
    with torch.no_grad():
        ppo.critic.obs_normalizer._mean.fill_(1.25)
    for mod in ppo.critic.mlp.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.reset_parameters()
    assert tuple(ppo.critic.obs_normalizer._mean.shape) == (1, 321)
    assert torch.allclose(ppo.critic.obs_normalizer._mean, torch.full((1, 321), 1.25))

    args = colab_polish.build_parser().parse_args(["--dry-run", "--updates", "180"])
    assert args.dry_run is True
    assert args.updates == 180
