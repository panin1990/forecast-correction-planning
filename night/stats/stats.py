"""Locked-protocol statistics and verification for night/runs (see night/LOCK.md).

Reads only saved files: runs/<model>/{fit,s0..s5}.npz written by night/src/trial.py and models/raw/first.npz.
Usage (from gap/public): python night/stats/stats.py [3073 3074 3072 lewm]
Exit code 1 when any check in checks.csv has bad > 0 (rows ending _info are reported, not failures).
"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ[k] = '1'
import ast, csv, gzip, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ['3073', '3074', '3072', 'lewm']
PRIMARY = ['3073', '3074']
POLICIES = 'ABCD'
METRICS = ['A', 'B', 'C', 'D', 'B-A', 'C-A', 'D-C', 'D-A', 'D-B', 'I']
STAGES, K, STEP = 6, 64, 25
BORDER = 1e-3  # px: a recomputed distance this close to 16 can flip between float32 torch and float64 numpy


def _extract(path, names, env):
    # Reuse the frozen definitions verbatim without importing their modules (those pull torch, models and MPS).
    tree = ast.parse(Path(path).read_text()); tree.body = [q for q in tree.body if getattr(q, 'name', '') in names]
    exec(compile(tree, str(path), 'exec'), env); return env


_geo = _extract(ROOT / 'final/geometry.py', ['free', 'geo'], dict(np=np))
_trial = _extract(ROOT / 'night/src/trial.py', ['pairs'], dict(np=np, free=_geo['free'], geo=_geo['geo'], print=lambda *a: None))
geo, free, pairs = _geo['geo'], _geo['free'], _trial['pairs']


def contrasts(x):
    a, b, c, d = np.asarray(x, float).T
    return dict(zip(METRICS, [a, b, c, d, b - a, c - a, d - c, d - a, d - b, (d - c) - (b - a)]))


def rho(x, y):
    """Spearman with average ranks for ties; nan when either side is constant."""
    def ranks(z):
        _, i, n = np.unique(z, return_inverse=True, return_counts=True); return (n.cumsum() - (n + 1) / 2)[i] - (len(z) - 1) / 2
    a, b = ranks(x), ranks(y); den = np.linalg.norm(a) * np.linalg.norm(b)
    return a @ b / den if den else np.nan


def counts(n, draws=10000):
    """Resample multiplicities of task rows; one matrix shared by every model, policy, prefix and metric."""
    rows = np.random.Generator(np.random.PCG64(129001)).integers(0, n, (draws, n))
    return np.bincount((rows + n * np.arange(draws)[:, None]).ravel(), minlength=draws * n).reshape(draws, n)


def boot(x, cnt):
    """Task-level means and their bootstrap replicates; nan rows are left out of both."""
    ok = np.isfinite(x); v = np.where(ok, x, 0.)
    with np.errstate(invalid='ignore', divide='ignore'):
        return v.sum(0) / ok.sum(0), (cnt @ v) / (cnt @ ok)


def four(p, g, f):
    """trial.four in float64."""
    d = p - g[:, None]; e = (p - f['u']) @ f['w'] + f['v'] - g[:, None]
    return np.stack([(h * h).sum(-1) for h in [d, e, d @ f['P'], e @ f['P']]], 1)


def check_tasks(xy):
    ref = pairs(121070, len(xy)); d = geo(*xy.astype(float).transpose(1, 0, 2))
    return [('tasks_reproduced', int((ref != xy).any((1, 2)).sum()), len(xy)),
            ('tasks_geodesic_175_250', int(((d < 175) | (d >= 250)).sum()), len(xy)),
            ('tasks_free', int((~free(xy[:, 0]) | ~free(xy[:, 1])).sum()), len(xy))]


def check_run(folder, far):
    name = folder.name; checks = []; timing = []; hits = []
    def bad(check, count, n): checks.append((name, check, int(count), int(n)))
    f = {k: v.astype(float) if k in {'u', 'v', 'w', 'P', 'V', 'lam'} else v for k, v in np.load(folder / 'fit.npz').items()}
    # trial.fit centres in float32 with the stored u, v, then solves in float64: mirror that order.
    x, y = f['x'][:512], f['y'][:512]; u32, v32 = f['u'].astype('f'), f['v'].astype('f')
    c = (x - u32).astype(float); w = np.linalg.solve(c.T @ c + .01 * np.eye(c.shape[1]), c.T @ (y - v32).astype(float))
    bad('fit_ridge', (~np.isclose(f['w'], w, rtol=1e-3, atol=1e-5 * abs(w).max())).sum() + (~np.isclose(f['u'], x.mean(0, dtype=float), atol=1e-5)).sum() + (~np.isclose(f['v'], y.mean(0, dtype=float), atol=1e-5)).sum(), w.size)
    P = f['V'] * (f['lam'] / f['lam'][0]) ** -1.  # beta=2: sqrt(lambda^-2)
    bad('sfa_projector_beta2', (~np.isclose(f['P'], P, rtol=1e-4, atol=1e-6 * abs(P).max())).sum(), P.size)
    xy0 = None; pos_prev = None; hit_prev = None
    for t in range(STAGES):
        s = dict(np.load(folder / f's{t}.npz'))
        if xy0 is None:
            xy0, g0 = s['xy'], s['g']; hit_prev = np.zeros(s['hit'].shape, bool); pos_prev = xy0[:, 0, None].repeat(4, 1)
            states = np.vstack([xy0.reshape(-1, 4), f['states'][:, :4], f['sstates'][:, :4], np.load(far)['xy'].reshape(-1, 4)])
            bad('states_unique', len(states) - len(np.unique(states, axis=0)), len(states))
        bad(f's{t}_xy_g_same', (not np.array_equal(s['xy'], xy0)) + (not np.array_equal(s['g'], g0)), 1)
        act = ~hit_prev; paths, picks, ids = s['paths'], s['picks'], s['ids']; n_act = int(act.sum())
        bad(f's{t}_only_active_moved', ((picks >= 0) != act).sum() + ((ids >= 0) != act).sum() + (np.isfinite(paths).all((-1, -2)) != act).sum() + (np.isnan(paths).all((-1, -2)) != ~act).sum(), act.size)
        bad(f's{t}_path_starts_at_pos', (paths[act][:, 0] != pos_prev[act]).any(-1).sum(), n_act)
        goal = s['xy'][:, None, None, 1].astype(float)
        with np.errstate(invalid='ignore'): d = np.linalg.norm(paths[:, :, 1:].astype(float) - goal, axis=-1).min(-1)
        expect = hit_prev | (act & (d < 16)); edge = act & (np.abs(d - 16) < BORDER); miss = expect != s['hit']
        bad(f's{t}_hit_from_paths', (miss & ~edge).sum(), n_act); bad(f's{t}_hit_border16_info', (miss & edge).sum(), n_act)
        bad(f's{t}_pos_is_path_end', (s['pos'] != np.where(act[..., None], np.nan_to_num(paths[:, :, -1]), pos_prev)).any(-1).sum(), act.size)
        groups, runs_ = {}, {}
        for i, h in zip(*np.where(act)):
            key = (i, pos_prev[i, h].tobytes()); groups.setdefault(key, set()).add(ids[i, h])
            runs_.setdefault((*key, picks[i, h]), []).append(paths[i, h])
        used = [min(q) for q in groups.values()]; jobs = int(s['jobs'])
        bad(f's{t}_ids_per_start', sum(len(q) != 1 for q in groups.values()) + (sorted(used) != list(range(len(used)))), len(groups))
        bad(f's{t}_jobs', (jobs != len(groups)) + (len(s['scores']) != jobs) + (len(s['p']) != jobs), 1)
        bad(f's{t}_shared_execution', sum(any(not np.array_equal(r[0], q) for q in r) for r in runs_.values()), len(runs_))
        if jobs:
            task = np.full(jobs, -1); task[ids[act]] = np.where(act)[0]; sc = s['scores'].astype(float)
            re = np.concatenate([four(s['p'][j:j + 128].astype(float), s['g'][task[j:j + 128]].astype(float), f) for j in range(0, jobs, 128)])
            bad(f's{t}_scores_recomputed', (~np.isclose(re, sc, rtol=1e-3, atol=1e-6 * sc.max())).sum(), sc.size)
            hh = np.where(act)[1]; bad(f's{t}_pick_is_first_argmin', (picks[act] != s['scores'].argmin(-1)[ids[act], hh]).sum(), n_act)
        if t == 0: s0 = {k: v for k, v in s.items() if k != 'p'}
        hits.append(s['hit']); hit_prev, pos_prev = s['hit'], s['pos']
        timing.append((name, t, jobs, float(s['seconds']), float(s['elapsed']), 1e3 * float(s['seconds']) / max(jobs, 1)))
        del s
    hits = np.array(hits); bad('hits_monotone', (hits[:-1] & ~hits[1:]).sum(), hits[0].size)
    timing.append((name, 'all', sum(r[2] for r in timing), sum(r[3] for r in timing), sum(r[4] for r in timing), 1e3 * sum(r[3] for r in timing) / max(sum(r[2] for r in timing), 1)))
    errors = []
    for split, sl in [('train512', slice(None, 512)), ('held128', slice(512, None))]:
        x, y = f['x'][sl].astype(float), f['y'][sl].astype(float); r = (x - f['u']) @ f['w'] + f['v']
        sq = [((q - y) ** 2).sum(1).mean() for q in (x, r)] + [(((q - y) @ f['P']) ** 2).sum(1).mean() for q in (x, r)]
        errors.append((name, split, len(x), *sq, sq[0] / x.shape[1], sq[1] / x.shape[1]))
    return dict(checks=checks, hits=hits, timing=timing, errors=errors, s0=s0, xy=xy0, fit=f)


def first_move(first, s0):
    """First-move candidates (shared by all weights) against one model's stage-0 scores and picks."""
    xy, dist, final, geod, end = (first[k].astype(float) for k in ['xy', 'dist', 'final', 'geod', 'end'])
    goal = xy[:, None, 1]; n = len(xy); rows = np.arange(n)[:, None]; picks, ids = s0['picks'], s0['ids']
    paths = s0['paths'].astype(float); sel = dist[rows, picks]
    real = np.linalg.norm(paths[:, :, 1:] - xy[:, None, None, 1], axis=-1).min(-1); hit = sel < 16
    checks = [('first_xy_same', int(not np.array_equal(first['xy'], s0['xy'])), 1),
              ('first_final_is_end_distance', int((~np.isclose(final, np.linalg.norm(end - goal, axis=-1), atol=1e-3)).sum()), final.size),
              ('first_min_le_final', int((dist > final + 1e-3).sum()), final.size),
              ('first_geodesic_ge_final', int((geod < final - 1e-3).sum()), final.size),
              ('first_ids_shared_by_policies', int((ids != ids[:, :1]).sum()), ids.size),
              ('first_end_is_selected_path', int((~np.isclose(end[rows, picks], paths[:, :, -1], atol=1e-4)).any(-1).sum()), picks.size),
              ('first_dist_is_selected_path', int((~np.isclose(sel, real, atol=1e-3)).sum()), picks.size),
              ('first_hit_is_selected_path', int(((hit != s0['hit']) & (np.abs(sel - 16) >= BORDER)).sum()), picks.size)]
    sc = s0['scores'][ids, np.arange(4)].astype(float); cov = (dist < 16).any(1); m = dict(pick=picks, hit=hit.astype(float))
    m['conditional'] = np.where(cov[:, None], hit, np.nan); m['coverage'] = cov[:, None].repeat(4, 1).astype(float)
    for key, truth in [('dist', dist), ('final', final), ('geod', geod)]:
        lo, span = truth.min(1, keepdims=True), np.ptp(truth, 1, keepdims=True); gap = truth[rows, picks] - lo
        m['value_' + key] = truth[rows, picks]; m['regret_' + key] = gap
        m['nregret_' + key] = np.divide(gap, span, out=np.zeros_like(gap), where=span > 0)
        m['rho_' + key] = np.array([[rho(sc[i, h], truth[i]) for h in range(4)] for i in range(n)])
    return m, checks, sc


FIRST = ['coverage', 'hit', 'conditional'] + [f'{a}_{b}' for a in ['rho', 'nregret', 'regret', 'value'] for b in ['dist', 'final', 'geod']]


def ci(b, q=(2.5, 97.5)):
    return np.nanpercentile(b, q, axis=0) if len(b) else np.full((2, b.shape[1]), np.nan)


def write(path, header, rows):
    with (gzip.open(path, 'wt', newline='') if path.suffix == '.gz' else open(path, 'w', newline='')) as fh:
        w = csv.writer(fh); w.writerow(header)
        w.writerows([[f'{v:.6g}' if isinstance(v, (float, np.floating)) else v for v in r] for r in rows])


def main(models=MODELS, runs=ROOT / 'night/runs', first=ROOT / 'night/models/raw/first.npz', out=ROOT / 'night/stats',
         far=ROOT / 'final/geometry/far.npz', draws=10000, tasks=True):
    out = Path(out); out.mkdir(exist_ok=True, parents=True)
    present = [m for m in models if all((Path(runs) / m / f).exists() for f in ['fit.npz', *[f's{t}.npz' for t in range(STAGES)]])]
    for m in models:
        if m not in present: print('missing, skipped:', m)
    res = {m: check_run(Path(runs) / m, far) for m in present}; checks = [r for m in present for r in res[m]['checks']]
    xy = res[present[0]]['xy']; n = len(xy)
    if tasks: checks += [('all', *r) for r in check_tasks(xy)]
    for a in present:
        for b in present:
            if a < b:
                checks.append((f'{a}|{b}', 'same_tasks', int(not np.array_equal(res[a]['xy'], xy) or not np.array_equal(res[b]['xy'], xy)), 1))
                checks.append((f'{a}|{b}', 'same_calibration_scenes', int(not np.array_equal(res[a]['fit']['states'], res[b]['fit']['states']) or not np.array_equal(res[a]['fit']['sstates'], res[b]['fit']['sstates'])), 1))
                checks.append((f'{a}|{b}', 'weights_differ', int(np.array_equal(res[a]['fit']['x'], res[b]['fit']['x'])), 1))
    cnt = counts(n, draws); summary = []; boots = {}
    def emit(model, steps, mean, b):
        lo, hi = ci(b); l2, h2 = ci(b, (1.25, 98.75))
        for j, k in enumerate(METRICS):
            strict = model in PRIMARY and steps == STAGES * STEP and k == 'I'
            summary.append((model, steps, k, mean[j], lo[j], hi[j], l2[j] if strict else '', h2[j] if strict else '', n))
    for t in range(STAGES):
        for m in present:
            c = contrasts(res[m]['hits'][t]); boots[m, t] = boot(np.stack(list(c.values()), 1), cnt); emit(m, STEP * (t + 1), *boots[m, t])
        if all(p in present for p in PRIMARY):
            (ma, ba), (mb, bb) = boots[PRIMARY[0], t], boots[PRIMARY[1], t]
            emit('mean2', STEP * (t + 1), (ma + mb) / 2, (ba + bb) / 2); emit('3074-3073', STEP * (t + 1), mb - ma, bb - ba)
    write(out / 'summary.csv', ['model', 'steps', 'metric', 'mean', 'lo95', 'hi95', 'lo975', 'hi975', 'tasks'], summary)
    key = {(r[0], r[1], r[2]): r for r in summary}; full = STAGES * STEP; verdict = []
    if all(p in present for p in PRIMARY):
        for p in PRIMARY:
            r = key[p, full, 'I']; verdict += [(f'I_{p}', r[3], r[6], r[7])]
            for k in ['D-C', 'D-A']:
                r = key[p, full, k]; verdict.append((f'{k}_{p} (descriptive)', r[3], r[4], r[5]))
        r = key['mean2', full, 'I']; verdict.append(('I_mean2 (95%, descriptive)', r[3], r[4], r[5]))
        ok = all(key[p, full, 'I'][6] > 0 for p in PRIMARY)
        verdict.append(('robust_transfer: both simultaneous 97.5% lower bounds of I > 0', int(ok), '', ''))
        verdict.append(('practical: D-C and D-A means > 0 on both (descriptive only)', int(all(key[p, full, k][3] > 0 for p in PRIMARY for k in ['D-C', 'D-A'])), '', ''))
    write(out / 'verdict.csv', ['item', 'value', 'lo', 'hi'], verdict)
    stage = {m: np.where(res[m]['hits'].any(0), STEP * (res[m]['hits'].argmax(0) + 1), 0) for m in present}
    write(out / 'tasks.csv', ['task'] + [f'{m}_{p}' for m in present for p in POLICIES], [[i, *np.concatenate([stage[m][i] for m in present])] for i in range(n)])
    write(out / 'timing.csv', ['model', 'stage', 'jobs', 'seconds', 'elapsed', 'ms_per_job'], [r for m in present for r in res[m]['timing']])
    write(out / 'errors.csv', ['model', 'split', 'n', 'l2_raw', 'l2_corr', 'sfa_raw', 'sfa_corr', 'mse_raw', 'mse_corr'], [r for m in present for r in res[m]['errors']])
    if Path(first).exists():
        fd = dict(np.load(first)); rows, per, cand = [], [], []
        for m in present:
            fm, fc, sc = first_move(fd, res[m]['s0']); checks += [(m, *r) for r in fc]
            mean, b = boot(np.concatenate([fm[k] for k in FIRST], 1), cnt); lo, hi = ci(b)
            for j, (k, p) in enumerate([(k, p) for k in FIRST for p in POLICIES]):
                rows.append((m, p, k, mean[j], lo[j], hi[j], int(np.isfinite(fm[k][:, j % 4]).sum())))
            per += [(m, i, p, *[fm[k][i, h] for k in ['pick', 'coverage', 'hit'] + FIRST[3:]]) for i in range(n) for h, p in enumerate(POLICIES)]
            cand += [(m, i, a, fd['dist'][i, a], fd['final'][i, a], fd['geod'][i, a], *sc[i, :, a]) for i in range(n) for a in range(K)]
        write(out / 'first.csv', ['model', 'policy', 'metric', 'mean', 'lo95', 'hi95', 'n'], rows)
        write(out / 'first_tasks.csv', ['model', 'task', 'policy', 'pick', 'coverage', 'hit'] + FIRST[3:], per)
        write(out / 'candidates.csv.gz', ['model', 'task', 'k', 'dist', 'final', 'geod'] + list(POLICIES), cand)
    else: print('missing, skipped first-move analysis:', first)
    write(out / 'checks.csv', ['model', 'check', 'bad', 'n'], checks)
    failed = [r for r in checks if r[2] and not r[1].endswith('_info')]
    for r in verdict: print(*r, sep='\t')
    print('checks failed:', failed if failed else 0)
    return len(failed)


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1:] or MODELS) else 0)
