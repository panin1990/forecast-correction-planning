"""Thin API over the vendored upstream TwoRoomEnv (env_tworoom.py, unchanged logic).

Every call builds a fresh env, so trials are isolated: no state, RNG or variation leaks between calls.
Images are HWC uint8 224x224 exactly as TwoRoomEnv.render() returns them.
"""
import numpy as np
from env_tworoom import TwoRoomEnv

BLOCK = 5  # official frameskip: one model action = 5 env actions, flattened to 10 dims


def reset(seed):
    """Official reset: same agent/target sampling as swm/TwoRoom-v1 with this seed."""
    env = TwoRoomEnv()
    obs, info = env.reset(seed=seed)
    return env, obs.numpy(), info


def step(env, action):
    obs, _, terminated, _, info = env.step(np.asarray(action, np.float32))
    return obs.numpy(), bool(terminated), info


def render(env):
    return env.render()


def frame_at(seed, pos):
    """Image of the env from `seed` with the agent placed at pos (x, y) in pixels."""
    env, _, _ = reset(seed)
    env._set_state(np.asarray(pos, np.float32))
    return env.render()


def trial(seed, actions, start=None, goal=None):
    """Isolated trial: reset(seed), optionally move agent to `start` / set goal to `goal`
    (same _set_state/_set_goal_state calls the official planning eval uses), then run `actions`.

    actions: (T, 2) env actions, or (K, 10) model blocks (each = 5 env actions, row-major).
    Returns dict: frames (T+1,224,224,3) uint8, pos (T+1,2), goal_img (agent drawn at goal),
    goal_pos, terminated (T,), actions (T,2).
    """
    env, _, _ = reset(seed)
    if start is not None:
        env._set_state(np.asarray(start, np.float32))
    if goal is not None:
        env._set_goal_state(np.asarray(goal, np.float32))
    a = np.asarray(actions, np.float32).reshape(-1, 2)
    frames, pos, done = [env.render()], [env.agent_position.numpy().copy()], []
    for u in a:
        _, t, _ = step(env, u)
        frames.append(env.render()); pos.append(env.agent_position.numpy().copy()); done.append(t)
    return dict(frames=np.stack(frames), pos=np.stack(pos), terminated=np.array(done), actions=a,
                goal_img=env._target_img.numpy().transpose(1, 2, 0), goal_pos=env.target_position.numpy().copy())


def blocks(env_actions):
    """(T,2) env actions -> (T//5, 10) model action blocks (dataset reshape((e-s)//frameskip, -1))."""
    a = np.asarray(env_actions, np.float32)
    return a.reshape(len(a) // BLOCK, BLOCK * 2)


def random_blocks(rng, k):
    """k model blocks of uniform env actions in [-1,1]; feed `blocks` output to the model, the flat
    (5k,2) actions to trial()."""
    a = rng.uniform(-1, 1, (k * BLOCK, 2)).astype(np.float32)
    return a, blocks(a)
