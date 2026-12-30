import unittest

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import classic_gym  # Register the environments.


# Each case supplies one safe transition and one transition through a bound.
CASES = {
    "cartpole-swingup-v0": (1200, [0., .1, 0., 0.], [.1], [3., 0., 1., 0.], [0.]),
    "evaporator-v0": (3600, [.5, 60.], [350., 200.], [.25, 60.], [100., 200.]),
    "mobile-v0": (1200, [0., 0., .4], [.2, .1], [2., 0., 0.], [.5, .5]),
}


class EnvironmentTests(unittest.TestCase):
    def test_gymnasium_contract(self):
        for name, (limit, *_) in CASES.items():
            with self.subTest(name=name), gym.make(name) as env:
                self.assertEqual(env.spec.max_episode_steps, limit)
                check_env(env.unwrapped, skip_render_check=True)

    def test_seed_and_state_replay(self):
        for name, (_, state, action, *_) in CASES.items():
            with self.subTest(name=name), gym.make(name) as env:
                before = np.random.get_state()
                first, _ = env.reset(seed=7)
                second, _ = env.reset()
                np.testing.assert_array_equal(first, env.reset(seed=7)[0])
                np.testing.assert_array_equal(second, env.reset()[0])
                after = np.random.get_state()
                for a, b in zip(before, after):
                    np.testing.assert_equal(a, b)
                options = {"initial_state": state}
                x, _ = env.reset(options=options)
                np.testing.assert_array_equal(x, state)
                x[:] = 0
                a = env.step(action)
                env.reset(seed=42, options=options)
                b = env.step(action)
                np.testing.assert_array_equal(a[0], b[0])
                self.assertEqual(a[1:], b[1:])
                self.assertEqual(a[2:4], (False, False))
                with self.assertRaises(ValueError):
                    env.reset(options={"initial_state": [np.nan] * len(state)})

    def test_time_limit_vs_constraint(self):
        for name, (_, state, action, edge, outward) in CASES.items():
            with self.subTest(name=name), gym.make(name, max_episode_steps=2) as env:
                env.reset(options={"initial_state": state})
                self.assertEqual(env.step(action)[2:4], (False, False))
                self.assertEqual(env.step(action)[2:4], (False, True))
                env.reset(options={"initial_state": edge})
                obs, reward, terminated, truncated, info = env.step(outward)
                self.assertEqual((terminated, truncated), (True, False))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertFalse(env.observation_space.contains(info["raw_state"]))
                np.testing.assert_array_equal(info["raw_state"], env.unwrapped.x)
                self.assertTrue(np.isfinite(reward))

    def test_rgb_array(self):
        for name in ("cartpole-swingup-v0", "mobile-v0"):
            with self.subTest(name=name), gym.make(name, render_mode="rgb_array") as env:
                env.reset(seed=3)
                frame = env.render()
                self.assertEqual(frame.dtype, np.uint8)
                self.assertEqual(frame.shape[-1], 3)
                self.assertGreater(frame.std(), 0)
                env.close()
