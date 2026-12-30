import numpy as np
import sympy as sy
from gymnasium import spaces

from classic_gym.envs.base import ControlEnv
from classic_gym.model import EnvModel

class EvaporatorModel(EnvModel):
    def gen_rhe_sympy(self):
        q  = sy.symbols('q:{0}'.format(self.NX))
        u  = sy.symbols('u:{0}'.format(self.NU))

        MAT = sy.Matrix([
           -q[0]*(0.150246233766234*q[1] - 0.0383501298701299*u[0] + 8.51922049350649)/20 + 0.025,
           (-0.025974025974026*u[1]*(3.46788*q[1] + 205.2) + \
            (u[1] + 48.8571428571429)*(-0.150246233766234*q[1] + 0.0383501298701299*u[0] + 1.48077950649351))\
            /(4*(u[1] + 48.8571428571429))
        ])

        return MAT

class Evaporator(ControlEnv):
    def __init__(self, dT=1, obs=10, render_mode=None):
        super().__init__(dT, obs, render_mode)
        self.NX = 2
        self.NU = 2

        self.model = EvaporatorModel(self.NX, self.NU)

        self.action_space = spaces.Box(low=100, high=400, shape=(2,))
        self.observation_space = spaces.Box(
            low=np.array([0.25, 40]),
            high=np.array([1., 80]),
            dtype=np.float64
        )

    def _sample_state(self):
        return self.np_random.uniform(self.observation_space.low, self.observation_space.high)

    def _reward(self, obs, act, crashed):
        cost = (23.8176373535448 * act[0] + 0.6 * act[1]
                + 1621.96634461555 - 86.86696632099708 * obs[1])
        return -cost
