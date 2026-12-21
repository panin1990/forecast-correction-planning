"""Replay archived choices using NumPy only, without model inference."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / 'night/audit'))
from geo_check import geodesic

MODELS = ('3073', '3074', '3072', 'lewm')


def actions(seed):
    # Match control.actions including RNG draw order, without importing torch.
    rng = np.random.default_rng(seed)
    n = 600 * 64
    base = rng.normal(size=(n, 1, 2))
    blocks = base + .85 * rng.normal(size=(n, 5, 2))
    a = blocks.repeat(5, axis=1) + rng.normal(0, .22, (n, 25, 2))
    return np.clip(a, -1, 1).astype('f').reshape(600, 64, 25, 2)


def step(x, a):
    # Original map: door centred at 49, radius-adjusted wall x=100..124.
    left = x[..., 0] < 112
    q = np.clip(x + 5 * a, 21, 203)
    u = q[..., 0]
    closed = np.abs(q[..., 1] - 49) > 15.75
    u[left & closed & (u > 100)] = 99.5
    u[~left & closed & (u < 124)] = 124.5
    return q


def read_csv(path):
    with path.open(newline='') as fp:
        return list(csv.DictReader(fp))


def inputs(name, study):
    if study == 2:
        rows = tasks = read_csv(REPO / f'night/paired/{name}.csv')
        keys = 'ABCD'
    else:
        rows = read_csv(REPO / f'night/transfer/paired{name}O.csv')
        tasks = [r for r in read_csv(REPO / 'night/transfer/tasks.csv') if r['map'] == 'O']
        for data in (rows, tasks):
            assert [int(r['id']) for r in data] == list(range(600))
        keys = ['A', 'BO', 'CO', 'DOO']
    xy = np.array([[r[k] for k in ('x', 'y', 'gx', 'gy')] for r in tasks], 'f')
    return xy.reshape(600, 2, 2), np.array([[int(r[k]) for k in keys] for r in rows])


def run(name, study, archive, output=ROOT):
    xy, expected = inputs(name, study)
    choices = archive[f's{study}_{name}']
    opposite = (xy[:, 0, 0] < 112) != (xy[:, 1, 0] < 112)
    pos = np.repeat(xy[:, 0, None], 4, axis=1)
    hit = np.zeros((600, 4), bool)
    crossed, available = hit.copy(), hit.copy()
    history, data = [], []
    for t in range(6):
        i, j = np.where(~hit)
        idx = np.arange(len(i))
        assert (choices[t][hit] == -1).all()
        choice = choices[t, i, j]
        assert ((choice >= 0) & (choice < 64)).all()
        picks = choice[idx, j] if study == 2 else choice
        a = actions((126000 if study == 2 else 510100) + t)[i]
        end, goal = pos[i, j, None], xy[i, 1]
        touch = np.zeros((len(i), 64), bool)
        through = touch.copy()
        for k in range(25):
            end = step(end, a[:, :, k])
            through |= (~touch) & ((end[:, :, 0] < 112) != (xy[i, 0, None, 0] < 112))
            touch |= np.linalg.norm(end - goal[:, None], axis=2) < 16
        if study == 2:
            # Columns: task, source, block, opposite, previously crossed,
            # any crossing, any hit, A:D crossings, A:D hits, A:D final distances.
            selected = end[idx[:, None], choice]
            dist = geodesic(selected.reshape(-1, 2), np.repeat(goal, 4, 0)).reshape(-1, 4)
            data.append(np.column_stack([
                i, j, np.full(len(i), t), opposite[i], crossed[i, j], through.any(1),
                touch.any(1), through[idx[:, None], choice], touch[idx[:, None], choice], dist,
            ]))
        available[i, j] |= touch.any(1)
        crossed[i, j] |= through[idx, picks]
        hit[i, j] = touch[idx, picks]
        pos[i, j] = end[idx, picks]
        history.append(crossed.copy())
    np.testing.assert_array_equal(hit, expected)
    print('Study', study, name, 'opposite:', opposite.sum(), 'crossed:', crossed[opposite].sum(0),
          'available:', available[opposite].sum(0), 'hit:', hit[opposite].sum(0), flush=True)
    np.savez_compressed(output / f'replay{study}_{name}.npz', opposite=opposite, crossed=crossed,
                        hit=hit, available=available, history=history, states=np.vstack(data) if data else [])


def replay(output=ROOT):
    with np.load(ROOT / 'choices.npz', allow_pickle=False) as archive:
        for study, names in ((2, MODELS), (3, MODELS[:2])):
            for n in names:
                run(n, study, archive, output)


if __name__ == '__main__':
    replay()
