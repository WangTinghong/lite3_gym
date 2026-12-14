import unittest

import torch
from deploy_lite3 import mirror_history, mirror_joints, run_policy
from rsl_rl.algorithms.ppo_dreamwaq import PPO_DreamWaQ
from rsl_rl.modules import ActorCriticDreamWaQ


class MirrorTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.ac = ActorCriticDreamWaQ(45, 48, 12, 225, 16, 3)
        self.ppo = PPO_DreamWaQ(self.ac, symmetry_loss_coef=0.05)
        self.x = torch.randn(4, 270)

    def test_mapping(self):
        mirrored = mirror_history(self.x)
        self.assertTrue(torch.equal(mirror_history(mirrored), self.x))
        self.assertTrue(torch.equal(self.ppo._mirror_obs_history(self.x), mirrored))
        self.assertTrue(torch.equal(mirrored[:, 9], -self.x[:, 12]))
        self.assertTrue(torch.equal(mirrored[:, -1], self.x[:, -4]))

    def test_inference(self):
        def apply(x, mode):
            return run_policy(self.ac, x, 45, True, mirror_mode=mode)
        ref = self.ac.act_inference(self.x[:, -45:], self.x[:, :-45])
        torch.testing.assert_close(apply(self.x, 'off'), ref)
        other = mirror_joints(apply(mirror_history(self.x), 'off'))
        torch.testing.assert_close(apply(self.x, 'only'), other)
        torch.testing.assert_close(apply(self.x, 'blend'), (ref + other) / 2)
        with self.assertRaises(ValueError):
            apply(self.x, 'invalid')

    def test_gradient(self):
        obs, hist = self.x[:, -45:], self.x[:, :-45]
        self.ac.act(obs, hist)
        dist = self.ac.distribution
        loss = self.ppo._compute_symmetry_loss(obs, hist, None)
        self.assertEqual(loss.item(), self.ppo._compute_symmetry_loss(obs, hist, None).item())
        self.assertIs(self.ac.distribution, dist)
        self.assertEqual(self.ppo._compute_symmetry_loss(obs, hist, torch.zeros(4)).item(), 0)
        loss.backward()
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in self.ac.actor.parameters()))
        self.assertTrue(all(p.grad is None for p in self.ac.vae.parameters()))


if __name__ == '__main__':
    unittest.main()
