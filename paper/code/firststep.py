"""First-decision diagnostics on the fresh original-layout tasks, per task, with paired bootstrap intervals.

Reads the cached first-stage forecasts of night/transfer (CPU only, no model forward) and writes
paper/data/firststep_tasks.csv (per-task normalised regret and pick per arm) and paper/data/firststep.csv.
Run from the repository root:  PYTHONPATH=.:final:night/src:night/transfer:night/audit python paper/code/firststep.py
"""
from maps import *
from trial import c
from run_transfer import dynamics
import csv

ARMS = ['A', 'B', 'C', 'D', 'top4', 'rest4']
out = Path('paper/data')

def arms(name, h='O'):
    z = np.load(cache / f'{name}{h}_0.npz'); f = np.load(cache / f'{name}O_fit.npz')
    V = f['V']; W = (f['lam'][0] / f['lam']) ** 2; g = z['g']; p = z['p'].astype(float); xy = z['xy']
    a = c.actions(seed(h) + 100, 600 * 64).reshape(600, 64, 25, 2)
    end, _ = dynamics(h, xy[:, 0], xy[:, 1], a)
    ds, _ = measure(h, end.reshape(-1, 2), np.repeat(xy[:, 1], 64, 0)); ds = ds.reshape(600, 64)
    reg = (ds - ds.min(1, keepdims=True)) / np.ptp(ds, axis=1)[:, None]
    x = (p - g[:, None]) @ V; u = (p - f['u']) @ f['w'] + f['v']; y = (u - g[:, None]) @ V
    sx = x * x @ W; sy = y * y @ W; a4 = x[..., :4] ** 2 @ W[:4]; b4 = y[..., :4] ** 2 @ W[:4]
    score = dict(A=((p - g[:, None]) ** 2).sum(-1), B=((u - g[:, None]) ** 2).sum(-1), C=sx, D=sy, top4=sx - a4 + b4, rest4=sy - b4 + a4)
    pick = {k: v.argmin(1) for k, v in score.items()}; i = np.arange(600)
    return {k: reg[i, pick[k]] for k in ARMS}, pick, {k: ds[i, pick[k]] for k in ARMS}

def ci(v, cnt):
    rep = cnt @ v / len(v); return v.mean(), *np.percentile(rep, [2.5, 97.5])

if __name__ == '__main__':
    out.mkdir(exist_ok=True); rng = np.random.default_rng(np.random.PCG64(601219))
    cnt = np.stack([np.bincount(rng.integers(0, 600, 600), minlength=600) for _ in range(40000)]).astype(float)
    rows = []; tasks_rows = []
    for name in ('3073', '3074'):
        reg, pick, ds = arms(name)
        with open(root / f'paired{name}O.csv') as fp:
            r = list(csv.DictReader(fp)); hit = {'D': np.array([int(q['DOO']) for q in r]), 'top4': np.array([int(q['top4']) for q in r]), 'C': np.array([int(q['CO']) for q in r])}
        for k in ARMS: rows.append([name, 'regret_' + k, *ci(reg[k], cnt)])
        for k in ('C', 'top4', 'rest4'): rows.append([name, f'regret_{k}-D', *ci(reg[k] - reg['D'], cnt)])
        rows.append([name, 'pixels_D', *ci(ds['D'], cnt)]); rows.append([name, 'pixels_top4', *ci(ds['top4'], cnt)]); rows.append([name, 'pixels_top4-D', *ci(ds['top4'] - ds['D'], cnt)])
        rows.append([name, 'same_pick_top4_D', *ci((pick['top4'] == pick['D']).astype(float), cnt)])
        rows.append([name, 'success_top4-D', *ci((hit['top4'] - hit['D']).astype(float), cnt)])
        for t in range(600): tasks_rows.append([name, t, *[f'{reg[k][t]:.6f}' for k in ARMS], *[pick[k][t] for k in ARMS], hit['C'][t], hit['D'][t], hit['top4'][t]])
    with open(out / 'firststep.csv', 'w') as fp:
        w = csv.writer(fp); w.writerow(['model', 'quantity', 'mean', 'lo95', 'hi95']); w.writerows([[a, b, *(f'{v:.6f}' for v in rest)] for a, b, *rest in rows])
    with open(out / 'firststep_tasks.csv', 'w') as fp:
        w = csv.writer(fp); w.writerow(['model', 'id', *['regret_' + k for k in ARMS], *['pick_' + k for k in ARMS], 'hit_C', 'hit_D', 'hit_top4']); w.writerows(tasks_rows)
    for r in rows: print(*r[:2], *(f'{v:.4f}' for v in r[2:]))
