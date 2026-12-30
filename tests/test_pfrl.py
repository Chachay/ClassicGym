import importlib.util
import unittest

import gymnasium as gym
import numpy as np

import classic_gym


@unittest.skipUnless(importlib.util.find_spec("pfrl"), "install the sac extra")
class AdapterTests(unittest.TestCase):
    def test_timeout_bootstraps_and_failure_terminates(self):
        from example.train_sac import PFRLEnv

        with gym.make("mobile-v0", max_episode_steps=1) as raw:
            env = PFRLEnv(raw, 3)
            self.assertTrue(env.observation_space.contains(env.reset()))
            obs, _, done, info = env.step(np.zeros(2, np.float32))
            self.assertTrue(env.observation_space.contains(obs))
            self.assertFalse(done)
            self.assertTrue(info["needs_reset"])

        with gym.make("mobile-v0") as raw:
            env = PFRLEnv(raw, 3)
            raw.reset(options={"initial_state": [2., 0., 0.]})
            _, _, done, info = env.step(np.ones(2, np.float32))
            self.assertTrue(done)
            self.assertFalse(info["needs_reset"])
            self.assertAlmostEqual(info["raw_state"][0], 2.025)
