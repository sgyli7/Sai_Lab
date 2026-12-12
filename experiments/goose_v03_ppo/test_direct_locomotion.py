import torch

from .direct_locomotion import planted_forward_motion, signed_velocity_reward
from .plant import PHYSICS_DT, SUBSTEPS


def test_discovery_does_not_credit_loaded_glide():
    contact = torch.zeros((3,SUBSTEPS,2,7))
    contact[:,:,0,1] = torch.tensor([80.,9.,0.])[:,None]
    contact[:,:,1,1] = torch.tensor([80.,151.,160.])[:,None]
    contact[...,3] = torch.arange(1,SUBSTEPS+1)[None,:,None]*PHYSICS_DT*.1
    contact[...,6] = .1
    heading = torch.tensor([[1.,0.]]).expand(3,2)
    drift = planted_forward_motion(contact,torch.zeros(3,2,2),heading)
    movement,self_reward = signed_velocity_reward(torch.full((3,),.1),torch.zeros(3),
                                                 torch.full((3,),.2),drift)
    torch.testing.assert_close(movement,torch.zeros(3),atol=1e-7,rtol=0.)
    torch.testing.assert_close(self_reward,torch.zeros(3),atol=1e-7,rtol=0.)


def test_discovery_counts_signed_motion_and_bounds_overspeed():
    forward = torch.tensor([.10,-.10,.20,.40])
    _,reward = signed_velocity_reward(forward,torch.zeros_like(forward),
                                     torch.full_like(forward,.20),torch.zeros_like(forward))
    torch.testing.assert_close(reward[:2].sum(),torch.zeros(()))
    assert reward[2] > 0.
    assert reward[2] > reward[3]
