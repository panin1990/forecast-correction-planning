"""Run from gap/public: ../../../../.pilot-env/bin/python env_test.py"""
import hashlib, numpy as np
from env import reset, step, trial, frame_at, random_blocks, blocks

h = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:12]

# same seed -> same reset; different seeds differ; agent and target in opposite rooms is NOT enforced upstream
e1, o1, _ = reset(0); e2, o2, _ = reset(0); e3, o3, _ = reset(1)
assert np.array_equal(o1, o2) and not np.array_equal(o1, o3)
print('reset(0) obs', o1.round(3), 'reset(1) obs', o3.round(3))

# isolation: a trial in between does not change the next one
a, b = random_blocks(np.random.default_rng(0), 5)
assert b.shape == (5, 10) and np.array_equal(blocks(a), b)
t1 = trial(7, a); trial(8, -a); t2 = trial(7, a)
assert all(np.array_equal(t1[k], t2[k]) for k in ('frames', 'pos', 'goal_img'))
print('trial(7) frames', t1['frames'].shape, h(t1['frames']), 'pos end', t1['pos'][-1].round(3))

# step = clamp(action)*speed(5) then collisions
env, o, _ = reset(3); p0 = env.agent_position.clone().numpy()
step(env, [2, 0]); d = env.agent_position.numpy() - p0
print('start', p0.round(3), 'step [2,0] moved', d.round(3))

# central wall blocks crossing outside door (door y in [35,63] by default)
t = trial(0, np.tile([1, 0], (40, 1)), start=(60, 160))
assert t['pos'][:, 0].max() < 112, t['pos'][-1]
t = trial(0, np.tile([1, 0], (40, 1)), start=(60, 49))
assert t['pos'][-1, 0] > 112
print('wall blocks at y=160 (x max %.2f), door passes at y=49' % trial(0, np.tile([1, 0], (40, 1)), start=(60, 160))['pos'][:, 0].max())

# start/goal images
s, g = frame_at(0, (60, 112)), trial(0, [], goal=(164, 112))['goal_img']
assert s.shape == g.shape == (224, 224, 3) and s.dtype == np.uint8
print('start img', h(s), 'goal img', h(g), 'red peak at', np.unravel_index(np.argmax(s[..., 0].astype(int) - s[..., 1]), s.shape[:2]))
print('ok')
