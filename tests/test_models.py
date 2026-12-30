import unittest

import numpy as np
from scipy.integrate import solve_ivp

from classic_gym.envs import CartPoleSwingUp, Evaporator, MobileRobot
from classic_gym.model import EnvModel


class Exponential(EnvModel):
    def __init__(self):
        self.f = lambda x, u: x


class ModelTests(unittest.TestCase):
    def test_fourth_order_convergence(self):
        model = Exponential()
        errors = [abs(model.step_sim(np.ones(1), None, 1., n)[0] - np.e)
                  for n in (10, 20, 40)]
        orders = np.log2(np.array(errors[:-1]) / errors[1:])
        np.testing.assert_allclose(orders, 4., atol=.1)

    def test_step_against_independent_integrator(self):
        for cls, x, u in [(CartPoleSwingUp, [0., .1, 0., 0.], [.1]),
                          (Evaporator, [.5, 60.], [350., 200.]),
                          (MobileRobot, [0., 0., .4], [.2, .1])]:
            with self.subTest(env=cls.__name__), cls() as env:
                env.reset(options={"initial_state": x})
                reference = solve_ivp(lambda t, y: env.model.f(y, u).ravel(),
                                      [0, env.dT], x, rtol=1e-12, atol=1e-14)
                self.assertTrue(reference.success)
                y, _, terminated, _, _ = env.step(u)
                self.assertFalse(terminated)
                np.testing.assert_allclose(y, reference.y[:, -1], rtol=2e-7, atol=2e-9)
