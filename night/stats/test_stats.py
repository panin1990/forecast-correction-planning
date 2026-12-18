import csv
from collections import defaultdict
import numpy as np, pytest
from scipy.stats import spearmanr
import stats as S

D, K, N = 8, 64, 30


def four(p, g, f):
    d = p - g[:, None]; e = (p - f['u']) @ f['w'] + f['v'] - g[:, None]
    return np.stack([(h * h).sum(-1) for h in [d, e, d @ f['P'], e @ f['P']]], 1)


def tasks(n=N, seed=5):
    rng = np.random.default_rng(seed); start = rng.uniform(30, 190, (n, 2))
    goal = start + rng.uniform(-70, 70, (n, 2))
    return np.stack([start, goal], 1).astype('f')


def steps(t, n=N):
    return np.random.default_rng(1000 + t).uniform(-5, 5, (n, K, 2)).astype('f')


def walk(start, step):
    return (start + np.arange(26, dtype='f')[:, None] * step).astype('f')


def fake_run(folder, xy, seed):
    """Mimics trial.prepare/simulate files with straight-line candidate paths."""
    folder.mkdir(parents=True); rng = np.random.default_rng(seed); n = len(xy)
    x = rng.normal(size=(640, D)).astype('f'); y = (.8 * x + .3 * rng.normal(size=x.shape)).astype('f')
    u = x[:512].mean(0); v = y[:512].mean(0); c = (x[:512] - u).astype(float)
    w = np.linalg.solve(c.T @ c + .01 * np.eye(D), c.T @ (y[:512] - v)).astype('f')
    V = rng.normal(size=(D, D)); lam = np.sort(rng.uniform(.05, 1, D)); P = (V * (lam / lam[0]) ** -1.).astype('f')
    same = np.random.default_rng(0)  # calibration scenes are shared by all weights
    f = dict(x=x, y=y, states=same.uniform(size=(640, 10)).astype('f'), u=u, v=v, w=w, P=P, V=V, lam=lam,
             Z=np.zeros((20, D), 'f'), sstates=same.uniform(size=(1000, 10)).astype('f'))
    np.savez(folder / 'fit.npz', **f)
    g = rng.normal(size=(n, D)).astype('f'); hit = np.zeros((n, 4), bool); pos = xy[:, 0, None].repeat(4, 1)
    for t in range(6):
        st = steps(t, n); batch = defaultdict(list)
        for i, h in zip(*np.where(~hit)): batch[i, pos[i, h].tobytes()].append(h)
        items = list(batch.items()); picks = np.full(hit.shape, -1); ids = picks.copy()
        paths = np.full((n, 4, 26, 2), np.nan, 'f'); p = rng.normal(size=(len(items), K, D)).astype('f')
        sc = four(p, g[[i for (i, _), _ in items]], f) if items else np.zeros((0, 4, K), 'f')
        for j, ((i, _), ks) in enumerate(items):
            start = pos[i, ks[0]].copy()
            for h in ks:
                pick = sc[j, h].argmin(); path = walk(start, st[i, pick])
                ids[i, h] = j; picks[i, h] = pick; paths[i, h] = path
                hit[i, h] = np.linalg.norm(path[1:] - xy[i, 1], axis=-1).min() < 16; pos[i, h] = path[-1]
        np.savez(folder / f's{t}.npz', xy=xy, g=g, hit=hit, pos=pos, picks=picks, ids=ids, paths=paths,
                 p=p, scores=sc, seconds=.5 + t, jobs=len(items), elapsed=1. + t)


def fake_first(file, xy):
    st = steps(0, len(xy)); path = xy[:, 0, None, None] + np.arange(26, dtype='f')[:, None] * st[:, :, None]
    d = np.linalg.norm(path - xy[:, None, None, 1], axis=-1)
    np.savez(file, xy=xy, dist=d[..., 1:].min(-1), final=d[..., -1], geod=1.1 * d[..., -1], end=path[:, :, -1])


@pytest.fixture
def world(tmp_path):
    xy = tasks(); far = tmp_path / 'far.npz'; np.savez(far, xy=-np.arange(12, dtype='f').reshape(3, 2, 2))
    for j, m in enumerate(S.MODELS): fake_run(tmp_path / 'runs' / m, xy, 10 + j)
    fake_first(tmp_path / 'first.npz', xy)
    return tmp_path, xy, far


def test_contrasts_follow_plan():
    c = S.contrasts(np.eye(4))
    assert list(c) == ['A', 'B', 'C', 'D', 'B-A', 'C-A', 'D-C', 'D-A', 'D-B', 'I']
    assert np.array_equal(c['I'], [1, -1, -1, 1]) and np.array_equal(c['D-A'], [-1, 0, 0, 1])


def test_rho_averages_tied_ranks():
    a = np.array([3, 1, 1, 2, 5, 5, 5]); b = np.array([1, 2, 2, 3, 3, 9, 0])
    assert np.isclose(S.rho(a, b), spearmanr(a, b).statistic)
    assert np.isnan(S.rho(np.ones(5), np.arange(5)))


def test_bootstrap_uses_pcg64_129001_rows():
    cnt = S.counts(7, draws=50)
    rows = np.random.Generator(np.random.PCG64(129001)).integers(0, 7, (50, 7))
    assert np.array_equal(cnt, np.stack([np.bincount(r, minlength=7) for r in rows]))


def test_interval_is_paired_and_skips_nan():
    x = np.array([1., 0, 1, np.nan, 1, 0]); cnt = S.counts(6, draws=200)
    mean, boot = S.boot(x[:, None], cnt)
    assert mean[0] == .6 and np.all((boot >= 0) & (boot <= 1))
    same = S.boot(np.stack([x, x], 1), cnt)[1]; assert np.array_equal(same[:, 0], same[:, 1])


def test_clean_run_passes_and_gives_prefix_hits(world):
    root, xy, far = world; r = S.check_run(root / 'runs' / '3073', far)
    assert all(row[2] == 0 for row in r['checks']), [row for row in r['checks'] if row[2]]
    last = np.load(root / 'runs' / '3073' / 's5.npz')['hit']
    assert np.array_equal(r['hits'][-1], last) and r['hits'].shape == (6, N, 4)
    assert (r['hits'][:-1] <= r['hits'][1:]).all()
    assert [row[:2] for row in r['timing']][:2] == [('3073', 0), ('3073', 1)]


def test_flipped_hit_is_reported(world):
    root, xy, far = world; f = root / 'runs' / '3074' / 's3.npz'; d = dict(np.load(f))
    i, h = np.argwhere(~d['hit'])[0]; d['hit'][i, h] = True; f.unlink(); np.savez(f, **d)
    bad = {row[1]: row[2] for row in S.check_run(root / 'runs' / '3074', far)['checks']}
    assert bad['s3_hit_from_paths'] >= 1


def test_heldout_errors_use_last_128(world):
    root, xy, far = world; f = np.load(root / 'runs' / '3073' / 'fit.npz')
    err = {row[1]: row for row in S.check_run(root / 'runs' / '3073', far)['errors']}
    x, y = f['x'][512:].astype(float), f['y'][512:].astype(float)
    assert err['held128'][2] == 128 and np.isclose(err['held128'][3], ((x - y) ** 2).sum(1).mean())
    r = (x - f['u']) @ f['w'] + f['v']
    assert np.isclose(err['held128'][6], (((r - y) @ f['P']) ** 2).sum(1).mean(), rtol=1e-5)


def test_first_move_matches_selected_paths(world):
    root, xy, far = world; first = dict(np.load(root / 'first.npz'))
    s0 = S.check_run(root / 'runs' / '3073', far)['s0']; m, checks, _ = S.first_move(first, s0)
    assert all(row[1] == 0 for row in checks), checks
    i = 0; pick = s0['picks'][i, 0]; d = first['dist'][i]
    assert np.isclose(m['nregret_dist'][i, 0], (d[pick] - d.min()) / np.ptp(d))
    assert np.isclose(m['rho_dist'][i, 0], spearmanr(s0['scores'][s0['ids'][i, 0], 0], d).statistic)
    first['end'][3, s0['picks'][3, 1]] += 1
    assert sum(row[1] for row in S.first_move(first, s0)[1]) >= 1


def test_main_writes_tables(world):
    root, xy, far = world; out = root / 'stats'
    S.main(S.MODELS, root / 'runs', root / 'first.npz', out, far, draws=300, tasks=False)
    rows = list(csv.DictReader(open(out / 'summary.csv')))
    key = {(r['model'], r['steps'], r['metric']): r for r in rows}
    for m in ['3073', '3074']: assert key[m, '150', 'I']['lo975'] != ''
    assert key['3072', '150', 'I']['lo975'] == '' and key['mean2', '150', 'I']['lo975'] == ''
    avg = (float(key['3073', '50', 'D-A']['mean']) + float(key['3074', '50', 'D-A']['mean'])) / 2
    assert np.isclose(float(key['mean2', '50', 'D-A']['mean']), avg)
    hit = np.load(root / 'runs' / '3072' / 's5.npz')['hit'].mean(0)
    assert np.isclose(float(key['3072', '150', 'C']['mean']), hit[2])
    for name in ['verdict', 'timing', 'errors', 'first', 'first_tasks', 'checks']:
        assert (out / f'{name}.csv').exists()
    assert all(r['bad'] == '0' for r in csv.DictReader(open(out / 'checks.csv')))


def test_tasks_reproduce_locked_draw():
    xy = S.pairs(121070, 6)
    assert all(row[1] == 0 for row in S.check_tasks(xy)), S.check_tasks(xy)
    xy[2, 1, 0] += .5
    assert sum(row[1] for row in S.check_tasks(xy)) >= 1
