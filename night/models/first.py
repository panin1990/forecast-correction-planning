"""Model-free replay of every first-stage proposal in night/src/trial.py: 600 pairs x 64 action sequences.

The first stage does not depend on the model: every proposal starts at xy[:,0] and uses
c.actions(126000, 600*64). So one run serves all checkpoints. Run from gap/public:
  PYTHONPATH=night/src:final:. ../../../.pilot-env/bin/python night/models/first.py
"""
import numpy as np, torch
from pathlib import Path
from trial import pairs, save, scene, execute, geo, free, c

c.device = 'cpu'  # navigate.py sets 'mps' on import; nothing here touches a model, keep it off anyway
torch.set_num_threads(1)


def main(out=Path('night/models/raw/first.npz'), n=600, k=64, seed=126000, base=130000):
    xy = pairs(121070, n)
    actions = c.actions(seed, n * k).reshape(n, k, 25, 2)
    dist = np.empty((n, k), 'f'); final = np.empty((n, k), 'f'); end = np.empty((n, k, 2), 'f')
    for i in range(n):
        # Same env construction as trial.simulate, so variations (speed, wall, door) match exactly.
        e = scene(base + i); e.agent_position = torch.tensor(xy[i, 0]); e.target_position = torch.tensor(xy[i, 1])
        for j in range(k):
            e.agent_position = torch.tensor(xy[i, 0])
            path, ds = execute(e, actions[i, j])
            dist[i, j] = ds.min(); final[i, j] = ds[-1]; end[i, j] = path[-1]
    # Collisions clamp the agent to x = 99.5 / 124.5 outside the door band and to the border by radius,
    # so end points lie in geo's free space. The upstream clamp picks the side by x < 112, not by the
    # side the agent came from. So leaving the door band from inside the wall zone puts the agent on
    # the far side: one step can jump up to ~13.5 px across the wall corner. Ends stay valid, but
    # paths are not continuous there. geo() asserts finiteness on any input, so points outside
    # free() would get a meaningless value: mark them NaN instead of trusting it.
    ok = free(end)
    goal = np.broadcast_to(xy[:, None, 1], end.shape)
    geod = np.full((n, k), np.nan, 'f')
    geod[ok] = geo(end[ok].astype(float), goal[ok].astype(float))
    print('ends outside free space:', int((~ok).sum()), 'hits (min dist < 16):', int((dist < 16).sum()))
    save(out, xy=xy, dist=dist, final=final, end=end, geod=geod)


if __name__ == '__main__':
    main()
