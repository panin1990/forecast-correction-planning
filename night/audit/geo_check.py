# Independent geodesic for the TwoRoom proxy used in final/geometry.py:
# free = x<=100 | x>=124 | 33.25<=y<=64.75 (agent centre; wall 107..117 widened by radius 7, door 49±14±1.75).
# Exact shortest path in a polygonal domain = Dijkstra on the visibility graph of the 4 channel corners.
# Compared against final/geometry.geo (imported only for comparison, never used to compute our values).
import sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / 'final')]
X0, X1, Y0, Y1 = 100.0, 124.0, 33.25, 64.75
CORNERS = np.array([[X0, Y0], [X1, Y0], [X0, Y1], [X1, Y1]])


def _interval(p, d, lo, hi):
    # open t-interval where lo < p + t d < hi, clipped to [0,1]
    with np.errstate(divide='ignore', invalid='ignore'):
        a, b = (lo - p) / d, (hi - p) / d
    t0, t1 = np.minimum(a, b), np.maximum(a, b)
    inside = (p > lo) & (p < hi)
    t0 = np.where(d == 0, np.where(inside, -np.inf, np.inf), t0)
    t1 = np.where(d == 0, np.where(inside, np.inf, -np.inf), t1)
    return np.maximum(t0, 0), np.minimum(t1, 1)


def visible(p, q, eps=1e-9):
    p, q = np.broadcast_arrays(np.asarray(p, float), np.asarray(q, float))
    d = q - p
    ax0, ax1 = _interval(p[..., 0], d[..., 0], X0, X1)
    ok = np.ones(p.shape[:-1], bool)
    for lo, hi in [(-np.inf, Y0), (Y1, np.inf)]:
        b0, b1 = _interval(p[..., 1], d[..., 1], lo, hi)
        ok &= ~(np.maximum(ax0, b0) < np.minimum(ax1, b1) - eps)
    return ok


def geodesic(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    n = a.shape[0]
    nodes = [a] + [np.broadcast_to(c, a.shape) for c in CORNERS] + [b]
    m = len(nodes)
    D = np.full((n, m, m), np.inf)
    for i in range(m):
        D[:, i, i] = 0
        for j in range(i + 1, m):
            w = np.where(visible(nodes[i], nodes[j]), np.hypot(*(nodes[i] - nodes[j]).T), np.inf)
            D[:, i, j] = D[:, j, i] = w
    for k in range(m):  # Floyd-Warshall on 6 nodes
        D = np.minimum(D, D[:, :, k:k + 1] + D[:, k:k + 1, :])
    return D[:, 0, -1]


def free(x):
    return (x[..., 0] <= X0) | (x[..., 0] >= X1) | ((x[..., 1] >= Y0) & (x[..., 1] <= Y1))


if __name__ == '__main__':
    import geometry as G
    rng = np.random.default_rng(1)
    # 1) unit cases where the answer is known by hand
    a = np.array([[95., 200.], [50., 49.], [50., 150.], [105., 50.]]); b = np.array([[130., 20.], [150., 49.], [150., 150.], [155., 50.]])
    hand = np.hypot(5, 135.25) + np.hypot(24, 31.5) + np.hypot(6, 13.25)
    print('hand case (95,200)->(130,20): ours', geodesic(a[:1], b[:1])[0], 'hand', hand, 'final.geo', G.geo(a[:1], b[:1])[0])
    print('test_geo cases ours', geodesic(a[1:], b[1:]), 'final.geo', G.geo(a[1:], b[1:]))
    # 2) random free pairs
    p = rng.uniform(21, 203, (400000, 2)); p = p[free(p)]; q = rng.uniform(21, 203, (len(p), 2)); keep = free(q); p, q = p[keep], q[keep]
    ours, theirs = geodesic(p, q), G.geo(p, q)
    diff = theirs - ours
    print('random free pairs', len(p), 'ours>theirs+1e-6', int((diff < -1e-6).sum()), 'theirs>ours+1e-6', int((diff > 1e-6).sum()),
          'max over', diff.max(), 'share', (diff > 1e-6).mean())
    worst = np.argsort(-diff)[:5]
    for w in worst: print('  example', p[w].round(2), q[w].round(2), 'ours', round(ours[w], 3), 'final', round(theirs[w], 3))
    # 3) the saved grid (final/geometry/grid.npz) and its band shares
    x = np.load(HERE.parents[1] / 'final/geometry/grid.npz')['x'].astype(float)
    i, j = np.triu_indices(len(x), 1)
    og = np.concatenate([geodesic(x[i[s:s + 200000]], x[j[s:s + 200000]]) for s in range(0, len(i), 200000)])
    tg = np.concatenate([G.geo(x[i[s:s + 200000]], x[j[s:s + 200000]]) for s in range(0, len(i), 200000)])
    dg = tg - og
    print('grid pairs', len(i), 'overestimated by final.geo', int((dg > 1e-6).sum()), 'max', dg.max(), 'bin(//10) changed', int(((tg // 10) != (og // 10)).sum()))
    np.save(HERE / 'grid_geodesic_ours.npy', og.astype('f4'))
    # 4) factorial tasks: band membership under the exact geodesic
    for b_, tag in enumerate(['near', 'far']):
        xy = np.load(HERE.parents[1] / f'final/geometry/{tag}.npz')['xy'].astype(float)
        o, t = geodesic(xy[:, 0], xy[:, 1]), G.geo(xy[:, 0], xy[:, 1])
        lo, hi = [(25, 75), (175, 250)][b_]
        print(tag, 'tasks', len(xy), 'final.geo in band', int(((t >= lo) & (t < hi)).sum()), 'exact in band', int(((o >= lo) & (o < hi)).sum()),
              'overestimated', int((t - o > 1e-6).sum()), 'max over', (t - o).max(), 'exact range', o.min().round(2), o.max().round(2),
              'same room', int(((xy[:, 0, 0] < 112) == (xy[:, 1, 0] < 112)).sum()), 'euclid min', np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1).min().round(2))
