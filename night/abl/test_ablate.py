import numpy as np, torch, pytest
import ablate

D = 12


def fake(seed=0, D=D):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(640, D, generator=g) * 2 + 1
    y = x @ (torch.eye(D) + .3 * torch.randn(D, D, generator=g)) + .5 + .2 * torch.randn(640, D, generator=g)
    u = x[:512].mean(0); v = y[:512].mean(0); c = (x[:512] - u).double()
    w = torch.linalg.solve(c.T @ c + .01 * torch.eye(D), c.T @ (y[:512] - v).double()).float()
    V = torch.randn(D, D, generator=g, dtype=torch.float64)
    lam = torch.linspace(.1, 2, D, dtype=torch.float64)
    P = (V * (lam[0] / lam)[None]).float()
    return dict(x=x, y=y, u=u, v=v, w=w, P=P, V=V, lam=lam)


def batch(seed=1, B=3, K=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, K, D, generator=g) * 2 + 1, torch.randn(B, D, generator=g) * 2 + 1


def reference(name, f, p, g):
    """Explicit float64 definitions: corrected prediction minus (possibly corrected) goal."""
    p, g = p.double(), g.double()[:, None]
    x, y = f['x'][:512].double(), f['y'][:512].double()
    u, v, w = f['u'].double(), f['v'].double(), f['w'].double()
    xc, yc = x - u, y - v
    aff = lambda q: (q - u) @ w + v
    V = f['V']; A = torch.linalg.inv(V)
    m = p.mean(1, keepdim=True)

    def sub(cols):
        # correct only the chosen whitened SFA coordinates, then map back
        d = (aff(p) - p) @ V; mask = torch.zeros(V.shape[1], dtype=torch.float64); mask[cols] = 1
        return p + (d * mask) @ A - g

    if name == 'identity': return p - g
    if name == 'mean': return p - u + v - g
    if name == 'scalar': return (p - u) * ((xc * yc).sum() / ((xc * xc).sum() + .01)) + v - g
    if name == 'diag': return (p - u) * ((xc * yc).sum(0) / ((xc * xc).sum(0) + .01)) + v - g
    if name == 'procrustes':
        U, _, Vt = torch.linalg.svd(xc.T @ yc); return (p - u) @ (U @ Vt) + v - g
    if name == 'linear': return p @ torch.linalg.solve(x.T @ x + .01 * torch.eye(D, dtype=torch.float64), x.T @ y) - g
    if name == 'affine': return aff(p) - g
    if name.startswith('slow'): return sub(list(range(int(name[4:]))))
    if name.startswith('rest'): return sub(list(range(int(name[4:]), D)))
    if name == 'both': return (p - g) @ w
    if name == 'goal': return p - ((g - v) @ torch.linalg.inv(w) + u)
    if name == 'setmean': return p - m + aff(m) - g
    if name == 'contrast': return m + (p - m) @ w - g
    raise KeyError(name)


def scores_of(e, P):
    return torch.stack([e.square().sum(-1), (e @ P.double()).square().sum(-1)], 1)


def small_dims(monkeypatch):
    monkeypatch.setattr(ablate, 'DIMS', (2, 4))


def test_names_and_shape(monkeypatch):
    small_dims(monkeypatch)
    names, score = ablate.build(fake())
    want = ['identity', 'mean', 'scalar', 'diag', 'procrustes', 'linear', 'affine', 'shuffle',
            'slow2', 'slow4', 'rest2', 'rest4', 'rand2', 'rand4',
            'both', 'goal', 'setmean', 'contrast']
    assert names == want
    p, g = batch()
    s = score(p, g)
    assert s.shape == (3, 2 * len(names), 7) and s.dtype == torch.float32 and torch.isfinite(s).all()


def test_identity_and_affine_match_trial_four(monkeypatch):
    from trial import four
    small_dims(monkeypatch)
    f = fake(); names, score = ablate.build(f); p, g = batch()
    s = score(p, g); ref = four(f)(p, g)
    i, a = names.index('identity'), names.index('affine')
    torch.testing.assert_close(s[:, [2 * i, 2 * a, 2 * i + 1, 2 * a + 1]], ref, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize('name', ['identity', 'mean', 'scalar', 'diag', 'procrustes', 'linear', 'affine',
                                  'slow2', 'slow4', 'rest2', 'rest4', 'both', 'goal', 'setmean', 'contrast'])
def test_each_policy_matches_explicit_definition(monkeypatch, name):
    small_dims(monkeypatch)
    f = fake(); names, score = ablate.build(f); p, g = batch()
    i = names.index(name)
    torch.testing.assert_close(score(p, g)[:, 2 * i:2 * i + 2].double(), scores_of(reference(name, f, p, g), f['P']),
                               rtol=1e-4, atol=1e-3)


def test_slow_and_rest_split_the_affine_correction(monkeypatch):
    small_dims(monkeypatch)
    f = fake(); names, maps, info = ablate.maps(f); I = torch.eye(D, dtype=torch.float64)
    M = dict(zip(names, maps))
    for k in (2, 4):
        s, r = M[f'slow{k}'], M[f'rest{k}']
        torch.testing.assert_close(s.M + r.M - I, M['affine'].M)
        torch.testing.assert_close(s.b + r.b, M['affine'].b)
    torch.testing.assert_close(M['setmean'].M + M['setmean'].H + M['contrast'].M + M['contrast'].H - I, M['affine'].M)


def test_random_subspaces_are_whitened_haar_projections(monkeypatch):
    small_dims(monkeypatch)
    f = fake(); names, maps, info = ablate.maps(f)
    V = f['V']; A = torch.linalg.inv(V)
    for k in (2, 4):
        Q = info['rand'][k]
        assert Q.shape == (D, k)
        torch.testing.assert_close(Q.T @ Q, torch.eye(k, dtype=torch.float64))
        Pi = V @ Q @ Q.T @ A
        M = maps[names.index(f'rand{k}')]
        torch.testing.assert_close(M.M, torch.eye(D, dtype=torch.float64) + (f['w'].double() - torch.eye(D, dtype=torch.float64)) @ Pi)
    # fixed seed: identical subspace on rebuild, different for a different dimension
    assert torch.equal(ablate.maps(f)[2]['rand'][2], info['rand'][2])


def test_shuffle_is_affine_fit_to_permuted_targets(monkeypatch):
    small_dims(monkeypatch)
    f = fake(); names, maps, info = ablate.maps(f); M = maps[names.index('shuffle')]
    perm = info['perm']; assert sorted(perm.tolist()) == list(range(512)) and (perm != np.arange(512)).mean() > .9
    x, y = f['x'][:512].double(), f['y'][:512].double()[perm]; u, v = x.mean(0), y.mean(0)
    w = torch.linalg.solve((x - u).T @ (x - u) + .01 * torch.eye(D, dtype=torch.float64), (x - u).T @ (y - v))
    torch.testing.assert_close(M.M, w); torch.testing.assert_close(M.b, v - u @ w)


def test_goal_reports_condition_and_falls_back_to_pinv(monkeypatch):
    small_dims(monkeypatch)
    f = fake(); info = ablate.maps(f)[2]
    assert info['goal'] == 'inv' and info['cond'] == pytest.approx(torch.linalg.cond(f['w'].double()).item())
    f['w'] = f['w'].clone(); f['w'][:, 0] = 0
    names, maps, info = ablate.maps(f)
    assert info['goal'] == 'pinv' and info['cond'] > 1e6
    assert torch.isfinite(maps[names.index('goal')].G).all()


def test_holdout_errors():
    f = fake(); names, maps, info = ablate.maps(f)
    err = ablate.holdout(f, names, maps)
    e = f['x'][512:].double() - f['y'][512:].double()
    assert err['identity'][0] == pytest.approx(e.square().sum(1).mean().item(), rel=1e-6)
    assert err['identity'][1] == pytest.approx((e @ f['P'].double()).square().sum(1).mean().item(), rel=1e-5)
    assert err['affine'][0] < err['mean'][0] < err['identity'][0]
    assert err['shuffle'][0] > err['affine'][0]


def test_quadratic_form_check_is_exact_in_float64(monkeypatch):
    small_dims(monkeypatch)
    f = fake(); names, maps, info = ablate.maps(f); p, g = batch(B=5, K=9)
    s32 = ablate.scorer(maps, f['P'])(p, g)
    q = ablate.quadratic(maps, f['P'], p, g)
    assert q.dtype == torch.float64 and q.shape == s32.shape
    torch.testing.assert_close(ablate.scorer(maps, f['P'], torch.float64)(p, g), q, rtol=1e-9, atol=1e-8)


def test_selection_metrics_with_ties():
    score = np.array([[3., 1, 1, 5], [0, 2, 2, 2]])
    dist = np.array([[9., 20, 4, 4], [30, 10, 10, 30]])
    geod = np.array([[9., np.nan, 4, 4], [np.nan, 10, 10, 30]])
    m = ablate.selection(score, dist, geod)
    # task 0 picks candidate 1 (first argmin), task 1 picks candidate 0
    np.testing.assert_array_equal(m['pick'], [1, 0])
    np.testing.assert_array_equal(m['hit'], [False, False])
    np.testing.assert_allclose(m['regret_dist'], [16, 20])
    np.testing.assert_allclose(m['nregret_dist'], [1, 1])
    np.testing.assert_allclose(m['rank_dist'], [4, 3.5])  # average ranks, 1 = best
    np.testing.assert_allclose(m['regret_geod'], [np.nan, np.nan])
    np.testing.assert_array_equal(m['tied'], [True, False])
    score2 = np.array([[1., 2, 3, 4]]); geod2 = np.array([[4., 8, np.nan, 4]])
    m2 = ablate.selection(score2, np.array([[16., 20, 4, 4]]), geod2)
    np.testing.assert_allclose(m2['rank_geod'], [1.5]); np.testing.assert_allclose(m2['nregret_geod'], [0])
    np.testing.assert_allclose(m2['nregret_dist'], [12 / 16])


def test_diagnose_end_to_end(tmp_path, monkeypatch):
    small_dims(monkeypatch)
    f = fake(); n, K = 20, 64
    rng = np.random.default_rng(0)
    runs = tmp_path / 'runs'; runs.mkdir()
    np.savez(runs / 'fit.npz', **{k: v.numpy() for k, v in f.items()})
    xy = rng.uniform(21, 203, (n, 2, 2)).astype('f')
    p = rng.normal(size=(n, K, D)).astype('f'); g = rng.normal(size=(n, D)).astype('f')
    ids = np.repeat(np.arange(n)[::-1, None], 4, 1)  # rows in another order than tasks
    rows = p[np.argsort(ids[:, 0])]  # trial stores row ids[i,0] for task i
    from trial import four
    cached = torch.cat([four(f)(torch.tensor(rows[j:j + 16]), torch.tensor(g[np.argsort(ids[:, 0])][j:j + 16])) for j in range(0, n, 16)])
    np.savez(runs / 's0.npz', xy=xy, g=g, p=rows, ids=ids, scores=cached.numpy())
    dist = rng.uniform(0, 100, (n, K)).astype('f'); geod = dist + 1; geod[0, 3] = np.nan
    np.savez(tmp_path / 'first.npz', xy=xy, dist=dist, geod=geod)
    out = tmp_path / 'out'
    rows, checks = ablate.diagnose(runs, tmp_path / 'first.npz', out, repeats=1)
    names = ablate.maps(f)[0]
    assert [r['policy'] for r in rows] == [f'{a}_{m}' for a in names for m in ('L2', 'SFA')]
    assert (out / 'table.csv').exists() and (out / 'checks.json').exists()
    assert checks['cache']['argmin_mismatch'] == 0 and checks['four']['argmin_mismatch'] == 0 and checks['quadratic']['argmin_mismatch'] == 0
    assert checks['quadratic']['max_rel'] < 1e-4
    with pytest.raises(AssertionError):
        ablate.diagnose(runs, tmp_path / 'first.npz', out, repeats=1)
