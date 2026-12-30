# ClassicGym

Three continuous-control environments for Gymnasium. The simulator exposes
symbolic dynamics and derivatives through `env.unwrapped.model`. CartPole and
Mobile Robot also provide a quadratic cost through `env.unwrapped.cost`.

## Install and test

Use Python 3.10 or newer. Run these commands from the repository root.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Run an episode

```python
import gymnasium as gym
import classic_gym  # Registers the three IDs.

with gym.make("cartpole-swingup-v0") as env:
    env.action_space.seed(0)
    obs, info = env.reset(seed=0)
    while True:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            break
```

| Environment | Observation | Action bounds per component | Control interval | Step limit |
|---|---|---|---|---|
| [cartpole-swingup-v0](https://github.com/Chachay/ClassicGym/wiki/Cart-Pole) | 4 | [−3, 3] | 0.05 s | 1200 |
| [evaporator-v0](https://github.com/Chachay/ClassicGym/wiki/Evaporator) | 2 | [100, 400] | 1 s | 3600 |
| [mobile-v0](https://github.com/Chachay/ClassicGym/wiki/Mobile-Robot) | 3 | [−0.5, 0.5] | 0.05 s | 1200 |

State and observations use float64. Actions use a float32 Box in physical
units and are clipped to the bounds. A state constraint violation sets
`terminated`. The reward uses the true state. The terminal observation is
clipped to its Box and `info["raw_state"]` preserves the overshoot.
Gymnasium's `TimeLimit` sets `truncated` at the step limit. Both flags can
be true on the same step. Direct class construction omits this wrapper.

CartPole and Mobile Robot support `render_mode="human"` for automatic
display and `render_mode="rgb_array"` for frames from `env.render()`.
Evaporator runs without rendering.

## Reproducing experiments

Version 0.1 retains the environment IDs and fixes the fourth stage of RK4.
Trajectories can differ from the original Gym implementation at commit
`929b885`. Record the commit, dependency versions, initial state, control
interval (`dT`), substep count (`obs`) and actions. Gymnasium seeds a
per-environment generator, so old seed values can give new initial states.
Use an explicit initial state to replay a case, for example
`env.reset(options={"initial_state": [0., 0.1, 0., 0.]})` for CartPole.
Call `reset()` without a seed to continue the generator sequence.

## Examples

```bash
python example/ddp.py --env mobile-v0 --seed 0 --steps 10
python example/ddp.py --env cartpole-swingup-v0 --render
```

The optional SAC example uses PFRL 0.4, which imports legacy Gym. Install
the extra in a separate environment if needed. The example normalizes
actions and observations to [−1, 1] and passes truncations to PFRL as
`needs_reset` so a time limit alone does not stop bootstrapping.

```bash
python -m pip install -e '.[sac]'
python example/train_sac.py --env mobile-v0 --gpu -1 --steps 12 --batch-size 4 --replay-start-size 8
```

This short CPU run checks the training interface. It does not measure
controller performance.

## Models

### CartPole Swing up
![CartPole](assets/cartpole.png)

### Evaporator
Evaporation process modeled in [Control studies on a model evaporation process](https://www.sciencedirect.com/science/article/pii/0959152494800251).

![Evaporator](assets/evaporator.png)

This figure is cited from the paper mentioned above.

### Mobile Robot
Roomba like mobile robot

![MobileRobot](assets/mobile_robot.png)
