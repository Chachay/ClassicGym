"""Shared Gymnasium interface for continuous-time control models."""

import gymnasium as gym
import numpy as np


class ControlEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dT, obs, render_mode):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")
        if not np.isfinite(dT) or dT <= 0:
            raise ValueError("dT must be finite and positive")
        if not isinstance(obs, (int, np.integer)) or obs < 1:
            raise ValueError("obs must be a positive number of integration steps")
        self.dT = float(dT)
        self.obs = obs
        self.render_mode = render_mode
        self.x = None
        self.time = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "initial_state" in options:
            state = np.array(options["initial_state"], dtype=np.float64, copy=True)
            if not self.observation_space.contains(state):
                raise ValueError("initial_state must lie inside observation_space")
            self.x = state
        else:
            self.x = self._sample_state()
        self.time = 0
        if self.render_mode == "human":
            self.render()
        return self.x.copy(), {}

    def step(self, action):
        if self.x is None:
            raise gym.error.ResetNeeded("Call reset() before step()")
        u = np.asarray(action, dtype=np.float64)
        if u.shape != self.action_space.shape or not np.isfinite(u).all():
            raise ValueError(f"Expected a finite action with shape {self.action_space.shape}")
        u = np.clip(u, self.action_space.low, self.action_space.high)
        self.x = self.model.step_sim(self.x, u, self.dT, self.obs)
        self.time += 1
        if not np.isfinite(self.x).all():
            raise FloatingPointError("Non-finite simulation state")
        terminated = not self.observation_space.contains(self.x)
        reward = float(self._reward(self.x, u, terminated))
        # Evaluate constraints and costs on the true state, including overshoot.
        info = {"raw_state": self.x.copy()} if terminated else {}
        observation = np.clip(self.x, self.observation_space.low, self.observation_space.high)
        if self.render_mode == "human":
            self.render()
        # gym.make applies the registered TimeLimit outside the simulator.
        return observation, reward, terminated, False, info

    def render(self):
        return None


class PlotEnv(ControlEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, dT, obs, render_mode):
        super().__init__(dT, obs, render_mode)
        self.metadata = dict(self.metadata, render_fps=max(1, round(1 / self.dT)))
        self._fig = None

    def render(self):
        if self.render_mode is None or self.x is None:
            return None
        if self._fig is None:
            if self.render_mode == "rgb_array":
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                self._fig = Figure()
                FigureCanvasAgg(self._fig)
                self._ax = self._fig.subplots()
            else:
                import matplotlib.pyplot as plt

                self._fig, self._ax = plt.subplots()
                plt.show(block=False)
        self._ax.clear()
        self._draw(self._ax)
        self._ax.set_aspect("equal")
        self._fig.canvas.draw()
        if self.render_mode == "rgb_array":
            return np.asarray(self._fig.canvas.buffer_rgba())[:, :, :3].copy()
        self._fig.canvas.flush_events()

    def close(self):
        if self._fig is not None:
            if self.render_mode == "human":
                import matplotlib.pyplot as plt

                plt.close(self._fig)
            self._fig = self._ax = None
