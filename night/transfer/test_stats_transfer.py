import csv
import numpy as np, pytest
from scipy.stats import norm
import stats_transfer as S

N = 600


def fake(path, h, seed, p=.4):
    names = S.expected_names(h); rng = np.random.default_rng(seed)
    np.savez(path, hit=rng.random((N, len(names))) < p, names=np.array(names))


def rates(names, **fix):
    """Rows of one synthetic map: every policy hits iff a shared Bernoulli does, except fixed columns."""
    rng = np.random.default_rng(1); base = rng.random(N) < .5; hit = np.repeat(base[:, None], len(names), 1)
    for k, v in fix.items(): hit[:, names.index(k)] = v
    return hit


def test_names_follow_D_R_P_and_maps():
    assert S.expected_names('U') == ['A', 'BO', 'BU', 'CO', 'CU', 'DOO', 'DOU', 'DUO', 'DUU']
    assert set(S.expected_names('L')) == {'A', 'BO', 'BL', 'CO', 'CL', 'DOO', 'DOL', 'DLO', 'DLL'}
    o = S.expected_names('O')
    assert set(o[:14]) == {'A', 'BO', 'BU', 'BL', 'CO', 'CU', 'CL', 'DOO', 'DOU', 'DUO', 'DUU', 'DOL', 'DLO', 'DLL'}
    assert o[14:] == ['top4', 'rest4', 'top8', 'top16'] + [f'rand{i}' for i in range(20)]


def test_load_rejects_wrong_names_or_shape(tmp_path):
    f = tmp_path / 'x.npz'; names = S.expected_names('U')
    np.savez(f, hit=np.zeros((N, 9), bool), names=np.array(names[::-1])); assert S.load(f, 'U')[0] == names[::-1]
    np.savez(f, hit=np.zeros((N, 9), bool), names=np.array(names[:-1] + ['DUL'])); pytest.raises(ValueError, S.load, f, 'U')
    np.savez(f, hit=np.zeros((N, 8), bool), names=np.array(names)); pytest.raises(ValueError, S.load, f, 'U')
    np.savez(f, hit=np.zeros((N, 9)), names=np.array(names)); pytest.raises(ValueError, S.load, f, 'U')


def test_blocked_replicates_equal_direct_resampling():
    h = np.random.default_rng(3).random((N, 5)) < .3
    rep = S.replicates(h.astype(float), draws=53, block=7)
    rows = np.random.Generator(np.random.PCG64(601219)).integers(0, 600, (53, 600))
    assert rows.dtype == np.int64 and np.allclose(rep, h[rows].mean(1), atol=1e-12)


def test_weights_parse_and_mean_of_random():
    names = S.expected_names('O'); w = S.weights('DOO-CO-BO+A', names)
    assert w[names.index('DOO')] == 1 and w[names.index('A')] == 1 and w[names.index('CO')] == -1 and abs(w).sum() == 4
    w = S.weights('top4-randmean', names); assert np.isclose(w[names.index('rand7')], -1 / 20) and np.isclose(w.sum(), 0)


def test_primary_family_is_twelve_tests_with_bonferroni():
    spec = [s for h in 'OUL' for s in S.specs(h) if s[0].startswith('primary')]
    assert len(spec) == 2 + 4  # per model: I_OO on U and L, four on O
    assert {s[2] for s in S.specs('U') if s[0] == 'primary_zero_shot'} == {'DOO-CO-BO+A'}
    local = {s[2]: s[3] for s in S.specs('O') if s[0] == 'primary_local'}
    assert local == {'top4-DOO': -.05, 'top4-CO': 0, 'top4-rest4': 0, 'top4-randmean': 0}
    assert np.isclose(S.ALPHA, .05 / 12)


def test_clear_effect_supported_and_null_indeterminate():
    names = S.expected_names('U'); w = S.weights('DOO-CO-BO+A', names)
    y = rates(names, DOO=True) @ w; rep = S.replicates(y[:, None], draws=500)[:, 0]
    row = S.summarize(y, rep, 0)
    assert row['mean'] > .4 and row['lower'] > 0 and row['verdict'] == 'supported'
    assert np.isclose(row['lower'], np.percentile(rep, 100 * .05 / 12))
    y = rates(names) @ w; row = S.summarize(y, S.replicates(y[:, None], draws=500)[:, 0], 0)
    assert row['mean'] == 0 and row['lower'] == 0 and row['verdict'] == 'indeterminate'  # strict >
    row = S.summarize(y - .04, S.replicates(y[:, None] - .04, draws=500)[:, 0], -.05)
    assert row['verdict'] == 'supported'


def test_percentile_interval_covers_true_paired_gap():
    hits = 0; reps = 200
    for s in range(reps):
        rng = np.random.default_rng(100 + s); u = rng.random(N)
        x = np.column_stack([u < .5, u < .55])  # true gap .05, discordance .05
        rep = S.replicates(x.astype(float), draws=400) @ np.array([-1., 1])
        lo, hi = np.percentile(rep, [2.5, 97.5]); hits += lo <= .05 <= hi
    assert 180 <= hits <= 199


def test_tied_random_mean_is_exactly_zero_not_rounding(tmp_path):
    names = S.expected_names('O'); hit = np.zeros((N, len(names)), bool)
    hit[:300, [names.index(k) for k in ['top4', *S.RANDOM]]] = True
    hit[:330, names.index('DOO')] = True  # top4-DOO = -.05 exactly at the margin: strict, so indeterminate
    (tmp_path / 'c').mkdir(); np.savez(tmp_path / 'c' / '3073O_5.npz', hit=hit, names=np.array(names))
    rows = {r['contrast']: r for r in S.main(tmp_path / 'c', tmp_path, draws=100) if r['family'] == 'primary_local' and r['model'] == '3073'}
    assert rows['top4-randmean']['mean'] == 0 and rows['top4-randmean']['lower'] == 0
    assert rows['top4-randmean']['verdict'] == 'indeterminate'
    assert rows['top4-DOO']['mean'] == -.05 and rows['top4-DOO']['verdict'] == 'indeterminate'


def test_power_matches_simulated_noninferiority():
    pd = .1; pw = S.power(pd)
    rng = np.random.default_rng(7); z = norm.ppf(1 - S.ALPHA); ok = 0; sims = 4000
    for _ in range(sims):
        x = rng.choice([-1., 0, 1], N, p=[pd / 2, 1 - pd, pd / 2])
        ok += x.mean() - z * np.sqrt(pd / N) > -.05
    assert abs(ok / sims - pw['power_gap0']) < .02
    assert np.isclose(pw['se'], np.sqrt(pd / N)) and np.isclose(pw['halfwidth95'], norm.ppf(.975) * np.sqrt(pd / N))


def test_main_writes_all_tables_and_marks_missing(tmp_path):
    cache = tmp_path / 'cache'; cache.mkdir()
    for j, m in enumerate(S.MODELS):
        for k, h in enumerate('OUL'):
            if (m, h) != ('3074', 'L'): fake(cache / f'{m}{h}_5.npz', h, 10 * j + k)
    S.main(cache, tmp_path, draws=300, block=64)
    rows = list(csv.DictReader(open(tmp_path / 'contrasts.csv')))
    prim = [r for r in rows if r['family'].startswith('primary')]
    assert len(prim) == 12 and sum(r['verdict'] == 'not_run' for r in prim) == 1
    absolute = {(r['model'], r['map'], r['contrast']) for r in rows if r['family'] == 'absolute'}
    assert len(absolute) == 2 * 38 + 2 * 9 + 9
    f = np.load(cache / '3073U_5.npz'); dou = f['hit'][:, list(f['names']).index('DOU')].mean()
    r = next(r for r in rows if (r['model'], r['map'], r['contrast']) == ('3073', 'U', 'DOU'))
    assert np.isclose(float(r['mean']), dou, atol=1e-6) and float(r['lo95']) <= dou <= float(r['hi95'])
    for r in rows: assert float(r['lo95']) <= float(r['mean']) + 1e-9 <= float(r['hi95']) + 2e-9 if r['mean'] else r['verdict'] == 'not_run'
    rnd = list(csv.DictReader(open(tmp_path / 'random.csv'))); assert len(rnd) == 2 * 21
    pw = list(csv.DictReader(open(tmp_path / 'power.csv')))
    assert sum(r['kind'] == 'planned' for r in pw) == 8 and sum(r['kind'] == 'achieved' for r in pw) == 11


def test_column_order_does_not_change_results(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    for d, rev in [(a, False), (b, True)]:
        (d / 'cache').mkdir(parents=True); names = S.expected_names('O'); rng = np.random.default_rng(4)
        hit = rng.random((N, len(names))) < .4
        if rev: names, hit = names[::-1], hit[:, ::-1]
        np.savez(d / 'cache' / '3073O_5.npz', hit=hit, names=np.array(names)); S.main(d / 'cache', d, draws=200)
    get = lambda d: {(r['contrast'], r['family']): (r['mean'], r['lo95'], r['lower']) for r in csv.DictReader(open(d / 'contrasts.csv'))}
    assert get(a) == get(b)
