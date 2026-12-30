import numpy as np
import sympy as sy
from gymnasium import spaces

from classic_gym.envs.base import PlotEnv
from classic_gym.model import EnvModel
from classic_gym.cost import quadraticCostModel

class RobotModel(EnvModel):
    def gen_rhe_sympy(self):
        Wheel_Distance = 0.235 #[m]

        q  = sy.symbols('q:{0}'.format(self.NX))
        u  = sy.symbols('u:{0}'.format(self.NU))

        v = (u[0] + u[1])/2
        omega = (u[0] - u[1])/Wheel_Distance

        f = sy.Matrix([
                v*sy.cos(q[2]),
                v*sy.sin(q[2]),
                omega
            ])
        return f

class MobileRobot(PlotEnv):
    def __init__(self, dT=0.05, obs=10, render_mode=None):
        super().__init__(dT, obs, render_mode)
        self.NX = 3
        self.NU = 2

        self.model = RobotModel(self.NX, self.NU)

        # Controller Weight
        Q = np.diag([10., 10., 1.])
        R = np.diag([10, 10])
        self.cost = quadraticCostModel(
            Q=Q, R=R,
            q=np.zeros(self.NX), r=np.zeros(self.NU),
            Q_term=Q, q_term=np.zeros(self.NX),
            NX=self.NX, NU=self.NU
        )

        self.action_space = spaces.Box(low=-0.5, high=0.5, shape=(2,))
        self.observation_space = spaces.Box(
            low=np.array([-2, -2, -6]),
            high=np.array([2,  2,  6]),
            dtype=np.float64
        )

    def _sample_state(self):
        return self.np_random.uniform([-2., -2., -np.pi], [2., 2., np.pi])

    def _draw(self, ax):
        from matplotlib.patches import Circle

        x, y, theta = self.x
        ax.add_patch(Circle((x, y), 0.1, color="r"))
        ax.arrow(x, y, 0.15 * np.cos(theta), 0.15 * np.sin(theta),
                 head_width=0.05, head_length=0.1, color="k")
        ax.arrow(0, 0, 0.15, 0, head_width=0.05, head_length=0.1, color="b")
        ax.set(xlim=(-2.1, 2.1), ylim=(-2.1, 2.1))

    def _reward(self, obs, act, crashed):
        return -self.cost.L(obs, act).item()
