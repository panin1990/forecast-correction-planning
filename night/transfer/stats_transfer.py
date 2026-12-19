"""Statistics for night/transfer/LOCK.md from saved final-stage hits only.

Reads cache/{3073,3074}{O,U,L}_5.npz (hit bool [600, n], names [n]); writes contrasts.csv, power.csv, random.csv.
Usage (from gap/public): python night/transfer/stats_transfer.py [cache_dir [out_dir]]
Policy names: A, B<R>, C<P>, D<R><P>; on O also top4, rest4, top8, top16, rand0..rand19.
"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ[k] = '1'
import csv, re, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
MODELS, MAPS, N = ['3073', '3074'], 'OUL', 600
ALPHA = .05 / 12  # joint Bonferroni over 4 zero-shot I + 8 local tests
MARGIN_NI = .05
RANDOM = [f'rand{i}' for i in range(20)]
SCALE = len(RANDOM)  # per-episode contrasts kept as exact integers in units of 1/SCALE, so ties stay exact under strict >


def expected_names(h):
    """Same order as run_transfer.policies; load() accepts any order."""
    maps = 'OUL' if h == 'O' else 'O' + h
    names = ['A'] + [c + j for c in 'BC' for j in maps] + ['D' + r + p for r in maps for p in maps if 'O' in (r, p) or r == p]
    return names + (['top4', 'rest4', 'top8', 'top16'] + RANDOM if h == 'O' else [])


def load(path, h):
    z = np.load(path); names = [str(x) for x in z['names']]; hit = z['hit']
    if sorted(names) != sorted(expected_names(h)) or len(set(names)) != len(names):
        raise ValueError(f'{path}: names {names}')
    if hit.dtype != bool or hit.shape != (N, len(names)):
        raise ValueError(f'{path}: hit {hit.dtype} {hit.shape}')
    return names, hit


def weights(expr, names):
    w = np.zeros(len(names))
    for sign, term in re.findall(r'([+-]?)([A-Za-z]+\d*)', expr):
        s = -1. if sign == '-' else 1.
        for t, f in ([(r, 1 / len(RANDOM)) for r in RANDOM] if term == 'randmean' else [(term, 1.)]):
            w[names.index(t)] += s * f
    return w


def crosses(h):
    """(R, P) source pairs: test map h uses {O,h}; O pools {O,U} and {O,L}, OO once."""
    sets = ['OU', 'OL'] if h == 'O' else ['O' + h]
    return list(dict.fromkeys(r + p for s in sets for r in s for p in s))


def specs(h):
    """(family, label, expression, margin); margin None = descriptive two-sided 95% only."""
    out = []
    if h == 'O':
        out += [('primary_local', e, e, m) for e, m in [('top4-DOO', -MARGIN_NI), ('top4-CO', 0), ('top4-rest4', 0), ('top4-randmean', 0)]]
    else:
        out.append(('primary_zero_shot', 'I_OO', 'DOO-CO-BO+A', 0))
    for rp in crosses(h):
        r, p = rp
        if rp != 'OO' or h == 'O':
            out.append(('interaction', f'I_{rp}', f'D{rp}-C{p}-B{r}+A', None))
        out += [('cross', e, e, None) for e in [f'D{rp}-A', f'D{rp}-C{p}', f'D{rp}-B{r}'] + ([f'D{rp}-DOO'] if rp != 'OO' else [])]
    src = sorted({c for rp in crosses(h) for c in rp}, key='OUL'.index)
    out += [('single', e, e, None) for j in src for e in [f'B{j}-A', f'C{j}-A'] + ([f'B{j}-BO', f'C{j}-CO'] if j != 'O' else [])]
    if h == 'O':
        done = {s[2] for s in out}
        out += [('local', e, e, None) for k in ['top4', 'top8', 'top16', 'rest4', 'randmean'] for e in [f'{k}-DOO', f'{k}-CO', f'{k}-A'] if e not in done]
        out += [('local', e, e, None) for e in ['top8-top4', 'top16-top4']]
        out += [('random', f'top4-{r}', f'top4-{r}', None) for r in RANDOM] + [('random', 'randmean', 'randmean', None)]
    return out


def replicates(Y, draws=40000, block=1000, scale=1):
    """Means of Y [600, k] / scale over the locked resamples PCG64(601219).integers(0, 600, (draws, 600)), one block at a time."""
    g = np.random.Generator(np.random.PCG64(601219)); n = len(Y); out = np.empty((draws, Y.shape[1]))
    for s in range(0, draws, block):
        b = min(block, draws - s); rows = g.integers(0, n, (b, n))
        cnt = np.bincount((rows + n * np.arange(b)[:, None]).ravel(), minlength=b * n).reshape(b, n)
        out[s:s + b] = cnt @ Y / (n * scale)
    return out


def summarize(y, rep, margin, scale=1):
    # discordant: share of episodes with a nonzero contrast (for absolute rows it is the success rate).
    lo, hi = np.percentile(rep, [2.5, 97.5])
    row = dict(mean=y.sum() / (len(y) * scale), lo95=lo, hi95=hi, lower='', alpha='', margin='', verdict='', n=len(y), discordant=float((y != 0).mean()))
    if margin is not None:
        lower = np.percentile(rep, 100 * ALPHA)
        row.update(lower=lower, alpha=ALPHA, margin=margin, verdict='supported' if lower > margin else 'indeterminate')
    return row


def power(pd, margin=-MARGIN_NI, n=N, se=None):
    """Normal approximation, true gap 0; se defaults to sqrt(pd/n) for a paired 0/1 difference with discordance pd.
    power_gap0 = P(one-sided lower bound > margin); equals ALPHA for margin 0. mde80 = true gap needed for 80% at margin 0."""
    se = np.sqrt(pd / n) if se is None else max(se, 1e-12); z = norm.ppf(1 - ALPHA)
    return dict(discordance=pd, margin=margin, se=se, halfwidth95=norm.ppf(.975) * se, halfwidth_bonf=z * se,
                power_gap0=norm.cdf(-margin / se - z), mde80=(z + norm.ppf(.8)) * se)


def write(path, header, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header)
        w.writerows([[f'{r[k]:.6g}' if isinstance(r[k], (float, np.floating)) else r[k] for k in header] for r in rows])


def main(cache=HERE / 'cache', out=HERE, draws=40000, block=1000):
    cache, out = Path(cache), Path(out); cells, cols, Y = [], [], []
    for m in MODELS:
        for h in MAPS:
            f = cache / f'{m}{h}_5.npz'
            if not f.exists():
                print('missing, no inference:', f); cells.append((m, h, None)); continue
            names, hit = load(f, h); x = hit.astype(float); cells.append((m, h, names))
            items = [('absolute', k, k, None) for k in expected_names(h)] + specs(h)
            for s in items:
                cols.append((m, h, *s)); Y.append(x @ np.rint(SCALE * weights(s[2], names)))
    Y = np.column_stack(Y) if Y else np.zeros((N, 0)); rep = replicates(Y, draws, block, SCALE)
    rows = [dict(model=m, map=h, family=fam, contrast=lab, expression=e, _j=j, **summarize(Y[:, j], rep[:, j], mg, SCALE))
            for j, (m, h, fam, lab, e, mg) in enumerate(cols)]
    for m, h, names in cells:
        if names is None:
            rows += [dict(model=m, map=h, family=fam, contrast=lab, expression=e, mean='', lo95='', hi95='', lower='', alpha=ALPHA,
                          margin=mg, verdict='not_run', n=0, discordant='') for fam, lab, e, mg in specs(h) if fam.startswith('primary')]
    header = ['model', 'map', 'family', 'contrast', 'expression', 'mean', 'lo95', 'hi95', 'alpha', 'lower', 'margin', 'verdict', 'n', 'discordant']
    write(out / 'contrasts.csv', header, rows)
    key = {(r['model'], r['map'], r['family'], r['contrast']): r for r in rows}
    pw = [dict(kind='planned', model='', map='', contrast='', **power(pd, mg)) for mg in [-MARGIN_NI, 0] for pd in [.05, .1, .2, .3]]
    for r in rows:
        if r['family'].startswith('primary') and r['verdict'] != 'not_run':
            pw.append(dict(power(r['discordant'], r['margin'], se=rep[:, r['_j']].std()), kind='achieved', model=r['model'], map=r['map'],
                           contrast=r['contrast'], halfwidth95=(r['hi95'] - r['lo95']) / 2, halfwidth_bonf=r['mean'] - r['lower']))
    write(out / 'power.csv', ['kind', 'model', 'map', 'contrast', 'discordance', 'margin', 'se', 'halfwidth95', 'halfwidth_bonf',
                              'power_gap0', 'mde80'], pw)
    rnd = []
    for m, h, names in cells:
        if h == 'O' and names is not None:
            for r in RANDOM + ['randmean']:
                a = key[m, 'O', 'absolute' if r != 'randmean' else 'random', r]
                d = key[m, 'O', 'random' if r != 'randmean' else 'primary_local', f'top4-{r}']
                rnd.append(dict(model=m, subspace=r, success=a['mean'], lo95=a['lo95'], hi95=a['hi95'],
                                top4_minus=d['mean'], top4_minus_lo95=d['lo95'], top4_minus_hi95=d['hi95']))
    write(out / 'random.csv', ['model', 'subspace', 'success', 'lo95', 'hi95', 'top4_minus', 'top4_minus_lo95', 'top4_minus_hi95'], rnd)
    for r in rows:
        if r['family'].startswith('primary'):
            print(r['model'], r['map'], r['contrast'], *(f'{r[k]:.4f}' if r[k] != '' else '' for k in ['mean', 'lower', 'lo95', 'hi95']), r['verdict'], sep='\t')
    return rows


if __name__ == '__main__':
    main(*sys.argv[1:3])
