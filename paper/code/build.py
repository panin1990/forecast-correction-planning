"""Build every number, table and figure of the note from the per-episode and summary CSVs in the repository.

Run from the repository root:  python paper/code/build.py
Needs numpy and matplotlib only; no model weights, no GPU. Writes paper/numbers.tex, paper/tables/*.tex, paper/fig/*.pdf.
The stored bootstrap intervals are used as they are (they belong to the locked analyses); this script recomputes
every point estimate from the per-episode outcome files and stops if one disagrees with the stored summary.
"""
import csv, gzip, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'paper'
(OUT / 'fig').mkdir(exist_ok=True); (OUT / 'tables').mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .6, 'lines.linewidth': 1, 'font.family': 'DejaVu Sans'})
COL = dict(A='#999999', B='#E69F00', C='#56B4E9', D='#0072B2', I='#D55E00', top='#009E73', rnd='#CC79A7')


def rows(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(ROOT / path)) as fp:
        return list(csv.DictReader(fp))


def paired(path):
    r = rows(path); return {k: np.array([float(x[k]) for x in r]) for k in r[0]}


NUM = {}
DIFF = lambda name: '-' in name or name in ('I', 'interaction') or name.startswith('I_')


def absf(v): return f'{100 * v:.1f}'
def ppf(v): return ('+' if v >= 0 else r'\ensuremath{-}') + f'{abs(100 * v):.1f}'
def cif(lo, hi, signed=True): f = ppf if signed else absf; return f'[{f(lo)}, {f(hi)}]'


def put(key, mean, lo=None, hi=None, signed=None):
    signed = DIFF(key.split('.')[-1]) if signed is None else signed
    NUM[key] = (ppf if signed else absf)(mean)
    if lo is not None: NUM[key + '.ci'] = cif(lo, hi, signed)
    VAL[key] = (mean, lo, hi)


VAL = {}

# ---------------------------------------------------------------- stored summaries -> keys
for r in rows('night/stats/summary.csv'):                      # locked replication, 600 shared far tasks
    if r['steps'] == '150':
        k = f"s.{r['model']}.{r['metric']}"; put(k, float(r['mean']), float(r['lo95']), float(r['hi95']))
        if r['lo975']: NUM[k + '.ci975'] = cif(float(r['lo975']), float(r['hi975']))
for band in ('far', 'near'):                                    # exploratory origin, checkpoint 3072
    for r in rows(f'final/geometry/{band}.csv'):
        put(f"o.{band}.{'I' if r['metric'] == 'interaction' else r['metric']}", float(r['mean']), float(r['lo']), float(r['hi']))
for r in rows('night/transfer/contrasts.csv'):                  # locked transfer and partial-correction study
    if not r['mean']: continue
    k = f"t.{r['model']}.{r['map']}.{r['contrast']}"; put(k, float(r['mean']), float(r['lo95']), float(r['hi95']), signed=r['family'] != 'absolute')
    if r['lower']: NUM[k + '.lower'] = ppf(float(r['lower'])); NUM[k + '.verdict'] = r['verdict']; VAL[k + '.lower'] = float(r['lower'])
    NUM[k + '.disc'] = absf(float(r['discordant']))
for r in rows('night/transfer/random.csv'):
    if r['subspace'] == 'randmean': put(f"t.{r['model']}.O.randmean", float(r['success']), float(r['lo95']), float(r['hi95']), signed=False)
for r in rows('night/runs/summary.csv'):                        # exploratory extras on 3072
    m = 'I' if r['metric'] == 'interaction' else r['metric']
    put(f"r.{r['study']}.{r['condition']}.{m}", float(r['mean']), float(r['lo']), float(r['hi']))
    if m in 'ABCD': NUM[f"r.{r['study']}.{r['condition']}.{m}.n"] = str(round(float(r['mean']) * int(r['n'])))
for r in rows('night/cem/out/table.csv'):
    m = 'I' if r['metric'] == 'interaction' else r['metric']
    put(f"cem.{r['planner']}.{m}", float(r['mean']), float(r['lo']), float(r['hi']), signed=DIFF(m) or r['planner'] == 'cem-fixed')
for name in ('3073', '3074'):
    for r in rows(f'night/runs/new{name}/summary.csv'):
        m = 'I' if r['metric'] == 'interaction' else r['metric']
        put(f"h5.{name}.{r['fit']}.{m}", float(r['mean']), float(r['lo']), float(r['hi']), signed=DIFF(m) or r['fit'] == 'difference')
for r in rows('paper/data/firststep.csv'):
    k = f"f.{r['model']}.{r['quantity']}"; v = [float(r[c]) for c in ('mean', 'lo95', 'hi95')]; VAL[k] = tuple(v)
    if r['quantity'].startswith('regret') and '-' in r['quantity']:
        NUM[k] = ('+' if v[0] >= 0 else r'\ensuremath{-}') + f'{abs(v[0]):.3f}'
        NUM[k + '.ci'] = '[' + ', '.join(('+' if x >= 0 else r'\ensuremath{-}') + f'{abs(x):.3f}' for x in v[1:]) + ']'
    elif r['quantity'].startswith('regret'): NUM[k] = f'{v[0]:.3f}'
    elif r['quantity'].startswith('same'): NUM[k] = absf(v[0]); NUM[k + '.ci'] = cif(v[1], v[2], False)
    elif r['quantity'].startswith('pixels'):
        f1 = lambda x: (('+' if x >= 0 else r'\ensuremath{-}') if '-' in r['quantity'] else '') + f'{abs(x):.1f}'
        NUM[k] = f1(v[0]); NUM[k + '.ci'] = f'[{f1(v[1])}, {f1(v[2])}]'

# ---------------------------------------------------------------- recompute point estimates from per-episode outcomes
def check(key, value, tol=6e-7):
    assert abs(VAL[key][0] - value) < tol, (key, VAL[key][0], value)


checked = 0
for m in ('3072', '3073', '3074', 'lewm'):
    d = paired(f'night/paired/{m}.csv'); assert len(d['A']) == 600
    for k in 'ABCD': check(f's.{m}.{k}', d[k].mean()); NUM[f's.{m}.{k}.n'] = str(int(d[k].sum())); checked += 1
    check(f's.{m}.I', (d['D'] - d['C'] - d['B'] + d['A']).mean()); checked += 1
    NUM[f's.{m}.DC.win'] = str(int(((d['D'] == 1) & (d['C'] == 0)).sum())); NUM[f's.{m}.DC.loss'] = str(int(((d['D'] == 0) & (d['C'] == 1)).sum()))
    NUM[f's.{m}.BA.win'] = str(int(((d['B'] == 1) & (d['A'] == 0)).sum())); NUM[f's.{m}.BA.loss'] = str(int(((d['B'] == 0) & (d['A'] == 1)).sum()))
for m in ('3073', '3074'):
    for h in 'OUL':
        d = paired(f'night/transfer/paired{m}{h}.csv'); assert len(d['A']) == 600
        for k, v in d.items():
            if k != 'id' and not k.startswith('rand'): check(f't.{m}.{h}.{k}', v.mean()); NUM[f't.{m}.{h}.{k}.n'] = str(int(v.sum())); checked += 1
        check(f't.{m}.{h}.I_OO', (d['DOO'] - d['CO'] - d['BO'] + d['A']).mean()); checked += 1
    d = paired(f'night/transfer/paired{m}O.csv'); rnd = np.mean([d[f'rand{i}'] for i in range(20)], 0)
    check(f't.{m}.O.randmean', rnd.mean()); check(f't.{m}.O.top4-DOO', (d['top4'] - d['DOO']).mean()); checked += 2
    NUM[f't.{m}.O.rand.min'] = absf(min(d[f'rand{i}'].mean() for i in range(20))); NUM[f't.{m}.O.rand.max'] = absf(max(d[f'rand{i}'].mean() for i in range(20)))
dist = paired('night/paired/distance.csv')
for b in range(9):
    s = slice(100 * b, 100 * b + 100); check(f'r.band150_all.{25 * b + 25}.I', (dist['D'][s] - dist['C'][s] - dist['B'][s] + dist['A'][s]).mean()); checked += 1
NUM['checked'] = str(checked)

# ---------------------------------------------------------------- one-off numbers recomputed from raw arrays
z = np.load(ROOT / 'sadl.npz'); p, y = z['p'].astype(float), z['y'].astype(float); u, v = p[:512].mean(0), y[:512].mean(0); g = p[:512] - u
W = np.linalg.solve(g.T @ g + .01 * np.eye(192), g.T @ (y[:512] - v))
raw = ((p[512:] - y[512:]) ** 2).mean(); cor = (((p[512:] - u) @ W + v - y[512:]) ** 2).mean()
NUM['pilot.mse.raw'] = f'{raw:.3f}'; NUM['pilot.mse.corr'] = f'{cor:.3f}'; NUM['pilot.mse.drop'] = f'{100 * (1 - cor / raw):.1f}'
for r in rows('final/fresh/full_ci.csv'):
    if r['metric'] in ('A.hit', 'B.hit'): NUM['pilot.' + r['metric'][0] + '.n'] = str(round(float(r['mean']) * 512)); NUM['pilot.' + r['metric'][0]] = absf(float(r['mean']))
    if r['metric'] == 'B-A.hit': NUM['pilot.B-A'] = ppf(float(r['mean'])); NUM['pilot.B-A.ci'] = cif(float(r['lo']), float(r['hi']))
for r in rows('night/stats/errors.csv'):
    if r['split'] == 'held128':
        for a, b, name in (('mse_raw', 'mse_corr', 'mse'), ('sfa_raw', 'sfa_corr', 'sfa')):
            x0, x1 = float(r[a]), float(r[b]); NUM[f"e.{r['model']}.{name}.raw"] = f'{x0:.3f}'; NUM[f"e.{r['model']}.{name}.corr"] = f'{x1:.3f}'
            NUM[f"e.{r['model']}.{name}.rel"] = ('+' if x1 >= x0 else r'\ensuremath{-}') + f'{abs(100 * (x1 / x0 - 1)):.0f}'
for r in rows('night/transfer/fits.csv'):
    NUM[f"w.{r['model']}.{r['map']}.top4"] = f"{100 * float(r['top4']):.1f}"; NUM[f"w.{r['model']}.{r['map']}.top1"] = f"{100 * float(r['top1']):.1f}"
    NUM[f"w.{r['model']}.{r['map']}.rand"] = f"{100 * float(r['random_mean']):.1f}"; NUM['w.rand.expected'] = f'{100 * 4 / 192:.1f}'
for r in rows('night/transfer/coverage.csv'):
    NUM[f"cov.{r['model']}.{r['map']}.{r['arm']}"] = r['ever_covered']
for m in ('3073', '3074'):
    for r in rows(f'night/transfer/encoder{m}.csv'):
        for k in ('R2_O', 'R2_local', 'rho_O', 'rho_local'): NUM[f"enc.{m}.{r['map']}.{k}"] = f'{float(r[k]):.2f}'
tasks = rows('night/transfer/tasks.csv')
for h in 'OUL':
    d = np.array([float(x['distance']) for x in tasks if x['map'] == h]); NUM[f'task.{h}.mean'] = f'{d.mean():.0f}'; NUM[f'task.{h}.detour'] = str(sum(int(x['detour']) for x in tasks if x['map'] == h))
online = rows('night/spectral/online.csv')
for r in online: NUM[f"g.{r['model']}.{r['beta']}.{r['arm']}.{r['k']}"] = r['hits']
for r in rows('night/transfer/power.csv'):
    if r['kind'] == 'planned' and r['margin'] == '-0.05': NUM[f"pow.{r['discordance']}"] = f"{100 * float(r['power_gap0']):.0f}"
abl = paired('night/paired/ablate.csv')
for k in abl:
    if k.endswith('_SFA') or k.endswith('_L2'): NUM['abl.' + k] = absf(abl[k].mean()); NUM['abl.' + k + '.n'] = str(int(abl[k].sum()))
NUM['abl.n'] = str(len(abl['x']))

real = {(r['model'], r['metric'], r['component']): r for r in rows('night/runs/real_ci.csv')}   # 600 x 64 first-decision candidate endpoints
for (m, metric, comp), r in real.items():
    x0, x1 = float(r['raw']), float(r['corrected']); k = f'm.{m}.{metric}.{comp}'
    NUM[k] = f'{x0:.3f}\\,$\\to$\\,{x1:.3f}'; rel = round(100 * (x1 / x0 - 1)); NUM[k + '.rel'] = ('' if rel == 0 else '+' if rel > 0 else r'\ensuremath{-}') + f'{abs(rel)}'
    NUM[k + '.sig'] = '' if float(r['lo']) * float(r['hi']) > 0 else '$^{\\circ}$'

def logodds(d, a, b, c0, d0, draws=10000, seed=20261219):
    """Interaction on the log-odds scale with a paired task bootstrap; 0.5 is added to every count (post hoc, descriptive)."""
    y = np.stack([d[a], d[b], d[c0], d[d0]], 1); n = len(y); rng = np.random.default_rng(np.random.PCG64(seed))
    def stat(s): q = s + .5; l = np.log(q / (n + 1 - q)); return (l[..., 3] - l[..., 2]) - (l[..., 1] - l[..., 0])
    cnt = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]).astype(float)
    return stat(y.sum(0)), *np.percentile(stat(cnt @ y), [2.5, 97.5])

for key, path, cols in [(f's.{m}', f'night/paired/{m}.csv', 'ABCD') for m in ('3072', '3073', '3074', 'lewm')] + \
                       [(f't.{m}.O', f'night/transfer/paired{m}O.csv', ('A', 'BO', 'CO', 'DOO')) for m in ('3073', '3074')]:
    v, lo, hi = logodds(paired(path), *cols); f = lambda x: ('+' if x >= 0 else r'\ensuremath{-}') + f'{abs(x):.2f}'
    NUM[key + '.logodds'] = f(v); NUM[key + '.logodds.ci'] = f'[{f(lo)}, {f(hi)}]'

for r in rows('night/audit/candidates.csv'):                    # first decision, Study 2, corrected path length
    NUM[f"rho.{r['name']}.{r['arm']}"] = ('+' if float(r['rho']) >= 0 else r'\ensuremath{-}') + f"{abs(float(r['rho'])):.2f}"
for r in rows('night/transfer/fresh.csv'):                      # first decision, Study 3
    if r['regret']: NUM[f"fr.{r['model']}.{r['map']}.{r['arm']}.regret"] = f"{float(r['regret']):.3f}"; NUM[f"fr.{r['model']}.{r['map']}.{r['arm']}.agree"] = absf(float(r['agreement_DOO']))
    if r['arm'] == 'mass4': NUM[f"fr.{r['model']}.{r['map']}.costshare4"] = f"{100 * float(r['corrected_share']):.1f}"
grid = rows('final/geometry/grid.csv')                          # mean latent distance by 10-pixel bins of path length, seed 3072
for name in ('L2', 'SFA'):
    v = np.array([float(r[name]) for r in grid]); NUM[f'sat.{name}.p90'] = f"{float(grid[int(np.argmax(v >= .9 * v.max()))]['px']):.0f}"
from statistics import NormalDist
for m in ('3073', '3074'):                                      # chance of establishing the 5 pp margin if the true gap were zero
    q = float(next(r for r in rows('night/transfer/contrasts.csv') if r['model'] == m and r['map'] == 'O' and r['contrast'] == 'top4-DOO')['discordant'])
    NUM[f'pow.{m}'] = f"{100 * NormalDist().cdf(.05 / (q / 600) ** .5 - NormalDist().inv_cdf(1 - .05 / 12)):.0f}"

def posthoc(d, expr, draws=10000, seed=20261219):
    """Paired task bootstrap of a difference of arms that the locked analyses did not tabulate (post hoc, descriptive)."""
    y = sum(sign * d[k] for sign, k in expr); n = len(y); rng = np.random.default_rng(np.random.PCG64(seed))
    rep = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]) @ y / n
    return y.mean(), *np.percentile(rep, [2.5, 97.5])

for m in ('3073', '3074'):
    for h in 'UL':
        d = paired(f'night/transfer/paired{m}{h}.csv'); put(f'p.{m}.{h}.both-Ronly', *posthoc(d, [(1, f'D{h}{h}'), (-1, f'D{h}O')]), signed=True)
        put(f'p.{m}.{h}.Ronly-A', *posthoc(d, [(1, f'D{h}O'), (-1, 'A')]), signed=True)

cov = {(r['model'], r['map'], r['arm']): r for r in rows('night/transfer/coverage.csv')}
for (m, h, arm), r in cov.items():
    if int(r['ever_covered']): NUM[f'conv.{m}.{h}.{arm}'] = f"{100 * int(r['success']) / int(r['ever_covered']):.0f}"
NUM['o.far.D-A'] = ppf(VAL['o.far.D'][0] - VAL['o.far.A'][0])
for r in rows('night/audit/geodesic.csv'): NUM[f"geo.{r['name']}.I"] = ppf(float(r['I_exact_subset']))

ft = rows('paper/data/firststep_tasks.csv')                     # first decision, Study 3, per task
for m in ('3073', '3074'):
    q = [r for r in ft if r['model'] == m]; d4 = np.array([float(r['regret_top4']) for r in q]); dd = np.array([float(r['regret_D']) for r in q])
    NUM[f'f.{m}.win'] = str(int((d4 < dd).sum())); NUM[f'f.{m}.loss'] = str(int((d4 > dd).sum())); NUM[f'f.{m}.tie'] = str(int((d4 == dd).sum()))
    NUM[f'f.{m}.px_top4'] = f"{VAL[f'f.{m}.pixels_top4'][0]:.0f}"; NUM[f'f.{m}.px_D'] = f"{VAL[f'f.{m}.pixels_D'][0]:.0f}"

re_ = rows('night/runs/real_errors.csv')                         # same residuals, slow-feature metric split into slowest 4 and other 188
cen = lambda m, metric, pred: float(next(r for r in re_ if r['model'] == m and r['metric'] == metric and r['prediction'] == pred)['centered'])
for m in ('3072', '3073', '3074'):
    drop = {k: cen(m, k, 'raw') - cen(m, k, 'corr') for k in ('SFA', 'slow4', 'rest')}; assert abs(drop['slow4'] + drop['rest'] - drop['SFA']) < 1e-5
    NUM[f'm.{m}.restshare'] = f"{100 * drop['rest'] / drop['SFA']:.0f}"

# ---------------------------------------------------------------- tables
S3 = dict(A='A', B='BO', C='CO', D='DOO', I='I_OO')
S3.update({'B-A': 'BO-A', 'D-C': 'DOO-CO'})
SETTINGS = [  # study, seed, role, key getter
    ('1', '3072', 'exploratory', lambda m: f'o.far.{m}'),
    ('2', '3073', 'primary', lambda m: f's.3073.{m}'),
    ('2', '3074', 'primary', lambda m: f's.3074.{m}'),
    ('2', '3072', 'secondary', lambda m: f's.3072.{m}'),
    ('3', '3073', 'secondary', lambda m: 't.3073.O.' + S3[m]),
    ('3', '3074', 'secondary', lambda m: 't.3074.O.' + S3[m]),
    ('2', 'orig.$^\\dagger$', 'secondary', lambda m: f's.lewm.{m}'),
]
with open(OUT / 'tables/factorial.tex', 'w') as fp:
    for i, (study, seed_, role, key) in enumerate(SETTINGS):
        ci = NUM[key('I') + '.ci975'] + '$^{*}$' if role == 'primary' else NUM[key('I') + '.ci']
        fp.write(' & '.join([study, seed_, role, NUM[key('A')], NUM[key('B')], NUM[key('B-A')], NUM[key('C')], NUM[key('D')], NUM[key('D-C')], NUM[key('I')], ci]) + ' \\\\\n')
        if i in (0, 3, 5): fp.write('\\addlinespace[2pt]\n')
with open(OUT / 'tables/transfer.tex', 'w') as fp:
    for m in ('3073', '3074'):
        for h, name in (('U', '11 px'), ('L', '126 px')):
            k = f't.{m}.{h}.'
            fp.write(' & '.join([m, name, NUM[k + 'A'], NUM[k + 'BO'], NUM[k + 'CO'], NUM[k + 'DOO'], NUM[k + f'B{h}'], NUM[k + f'D{h}O'], NUM[k + f'DO{h}'], NUM[k + f'D{h}{h}'], NUM[k + 'I_OO'],
                                 NUM[k + 'I_OO.lower'], 'yes' if NUM[k + 'I_OO.verdict'] == 'supported' else 'no']) + ' \\\\\n')
with open(OUT / 'tables/reverse.tex', 'w') as fp:
    for m in ('3073', '3074'):
        k = f't.{m}.O.'
        fp.write(' & '.join([m, NUM[k + 'DOO'], NUM[k + 'DUO'], NUM[k + 'DOU'], NUM[k + 'DUU'], NUM[k + 'DUU-DOO'] + ' ' + NUM[k + 'DUU-DOO.ci'],
                             NUM[k + 'DLO'], NUM[k + 'DOL'], NUM[k + 'DLL'], NUM[k + 'DLL-DOO'] + ' ' + NUM[k + 'DLL-DOO.ci']]) + ' \\\\\n')
with open(OUT / 'tables/primary.tex', 'w') as fp:
    LAB = {'I_OO': 'interaction $I$, nothing refitted', 'top4-DOO': 'four slowest $-$ all 192', 'top4-CO': 'four slowest $-$ none',
           'top4-rest4': 'four slowest $-$ other 188', 'top4-randmean': 'four slowest $-$ random four'}
    for h, hn in (('U', 'door moved 11 px'), ('L', 'door moved 126 px'), ('O', 'original layout')):
        for c_ in (['I_OO'] if h != 'O' else ['top4-DOO', 'top4-CO', 'top4-rest4', 'top4-randmean']):
            for m in ('3073', '3074'):
                k = f't.{m}.{h}.{c_}'
                fp.write(' & '.join([hn, m, LAB[c_], NUM[k], NUM[k + '.ci'], NUM[k + '.lower'], r'$>-5$' if c_ == 'top4-DOO' else '$>0$',
                                     'met' if NUM[k + '.verdict'] == 'supported' else 'not met']) + ' \\\\\n')
with open(OUT / 'tables/partial.tex', 'w') as fp:
    for m in ('3073', '3074'):
        k = f't.{m}.O.'
        fp.write(' & '.join([m, NUM[k + 'CO'], NUM[k + 'randmean'], NUM[k + 'rest4'], NUM[k + 'top4'], NUM[k + 'top8'], NUM[k + 'top16'], NUM[k + 'DOO'],
                             NUM[k + 'top4-DOO'], NUM[k + 'top4-DOO.ci'], NUM[k + 'top4-DOO.lower']]) + ' \\\\\n')
with open(OUT / 'tables/grid.tex', 'w') as fp:
    for m in ('3072', '3073', '3074'):
        for b in ('raw', '0.0', '0.5', '1.0', '1.5', '2.0', '2.5', '3.0'):
            g_ = lambda arm, k: NUM.get(f'g.{m}.{b}.{arm}.{k}', '--')
            fp.write(' & '.join([m if b == 'raw' else '', 'L2' if b == 'raw' else b, g_('none', 0), g_('full', 0), g_('partial', 1), g_('partial', 4), g_('trunc', 4), g_('both', 4)]) + ' \\\\\n')
        if m != '3074': fp.write('\\addlinespace[2pt]\n')
with open(OUT / 'tables/errors.tex', 'w') as fp:
    for m, name in (('3072', '3072'), ('3073', '3073'), ('3074', '3074'), ('lewm', 'orig.$^\\dagger$')):
        e = lambda metric, comp: NUM[f'm.{m}.{metric}.{comp}'] + ' (' + NUM[f'm.{m}.{metric}.{comp}.rel'] + '\\%)' + NUM[f'm.{m}.{metric}.{comp}.sig']
        fp.write(' & '.join([name, e('L2', 'common'), e('L2', 'centered'), NUM[f's.{m}.B-A'], e('SFA', 'common'), e('SFA', 'centered'), NUM[f's.{m}.D-C']]) + ' \\\\\n')

# ---------------------------------------------------------------- numbers.tex
with open(OUT / 'numbers.tex', 'w') as fp:
    fp.write('% generated by paper/code/build.py; do not edit\n')
    fp.write('\\newcommand{\\N}[1]{\\ifcsname num@#1\\endcsname\\csname num@#1\\endcsname\\else\\errmessage{undefined number #1}\\fi}\n')
    for k in sorted(NUM): fp.write(f'\\expandafter\\def\\csname num@{k}\\endcsname{{{NUM[k]}}}\n')
json.dump({k: v for k, v in VAL.items()}, open(OUT / 'data/values.json', 'w'), indent=0)

# ---------------------------------------------------------------- figure 1: effect of the correction under each cost, and their difference
def err(ax, y, key, color, marker='o', fill=True, ci975=False, **kw):
    m, lo, hi = VAL[key]
    ax.errorbar(100 * m, y, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt=marker, ms=4, color=color, mfc=color if fill else 'white', capsize=0, elinewidth=1, **kw)


FOREST = [
    ('Study 1: seed 3072 (exploratory)', 'o.far.B-A', 'o.far.D-C', 'o.far.I'),
    ('Study 2: seed 3073 (primary)', 's.3073.B-A', 's.3073.D-C', 's.3073.I'),
    ('Study 2: seed 3074 (primary)', 's.3074.B-A', 's.3074.D-C', 's.3074.I'),
    ('Study 2: seed 3072, new tasks', 's.3072.B-A', 's.3072.D-C', 's.3072.I'),
    ('Study 3: seed 3073, original layout', 't.3073.O.BO-A', 't.3073.O.DOO-CO', 't.3073.O.I_OO'),
    ('Study 3: seed 3074, original layout', 't.3074.O.BO-A', 't.3074.O.DOO-CO', 't.3074.O.I_OO'),
    ('Study 3: seed 3073, door moved 11 px (primary)', 't.3073.U.BO-A', 't.3073.U.DOO-CO', 't.3073.U.I_OO'),
    ('Study 3: seed 3074, door moved 11 px (primary)', 't.3074.U.BO-A', 't.3074.U.DOO-CO', 't.3074.U.I_OO'),
    ('Study 3: seed 3073, door moved 126 px (primary)', 't.3073.L.BO-A', 't.3073.L.DOO-CO', 't.3073.L.I_OO'),
    ('Study 3: seed 3074, door moved 126 px (primary)', 't.3074.L.BO-A', 't.3074.L.DOO-CO', 't.3074.L.I_OO'),
    ('Study 2: original-release checkpoint', 's.lewm.B-A', 's.lewm.D-C', 's.lewm.I'),
]
fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.06))
for i, (label, ba, dc, ii) in enumerate(FOREST):
    y0 = -i
    err(a0, y0 + .16, ba, COL['B'], label='under the Euclidean cost' if i == 0 else None)
    err(a0, y0 - .16, dc, COL['D'], marker='s', label='under the slow-feature cost' if i == 0 else None)
    err(a1, y0, ii, COL['I'], marker='D')
for ax in (a0, a1):
    ax.axvline(0, color='k', lw=.6); ax.set_ylim(-len(FOREST) + .4, .6)
    for yy in (-.5, -3.5, -5.5, -9.5): ax.axhline(yy, color='#cccccc', lw=.5, ls=':')
a0.set_yticks([-i for i in range(len(FOREST))]); a0.set_yticklabels([f[0] for f in FOREST])
a0.set_xlabel('change in success rate (percentage points)'); a1.set_xlabel('interaction $I$ (percentage points)')
a0.set_title('(a) effect of the forecast correction', loc='left'); a1.set_title('(b) slow-feature effect minus Euclidean effect', loc='left')
fig.legend(*a0.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.42, 1.07), ncol=2, frameon=False, handletextpad=.2, columnspacing=1.5)
fig.savefig(OUT / 'fig/forest.pdf', bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---------------------------------------------------------------- figure 2: layouts and transfer across door positions
from matplotlib.patches import Rectangle
fig = plt.figure(figsize=(6.6, 2.0)); gs = fig.add_gridspec(1, 4, width_ratios=[.62, .12, 1, 1], wspace=.1)
am = fig.add_subplot(gs[0]); axes = [fig.add_subplot(gs[2])]; axes.append(fig.add_subplot(gs[3], sharey=axes[0])); plt.setp(axes[1].get_yticklabels(), visible=False)
am.add_patch(Rectangle((0, 0), 224, 224, fc='#eeeeee', ec='none')); am.add_patch(Rectangle((14, 14), 196, 196, fc='white', ec='none'))
am.add_patch(Rectangle((107, 14), 10, 196, fc='#444444', ec='none'))
am.add_patch(Rectangle((107, 49 - 14), 10, 28, fc='white', ec='none'))
for yy, ty, label, color in ((38, 26, '11 px', COL['B']), (49, 66, 'original', COL['D']), (175, 196, '126 px', COL['I'])):
    am.plot([100, 124], [yy, yy], color=color, lw=1.6, solid_capstyle='butt'); am.annotate(label, (100, yy), (20, ty), color=color, fontsize=6.5, va='center', arrowprops=dict(arrowstyle='-', color=color, lw=.5, shrinkA=1, shrinkB=0))
t0 = [r for r in tasks if r['map'] == 'O'][0]; sx, sy, gx, gy = (float(t0[k]) for k in ('x', 'y', 'gx', 'gy'))
am.plot([sx, 112, gx], [sy, 49, gy], color='#777777', lw=.8, ls='--'); am.plot(sx, sy, 'o', color='k', ms=3.5); am.plot(gx, gy, '*', color='k', ms=6)
am.set_xlim(0, 224); am.set_ylim(224, 0); am.set_aspect('equal'); am.set_xticks([]); am.set_yticks([]); am.set_title('(a) layouts', loc='left')
for sp in am.spines.values(): sp.set_visible(False)
ARMS = [('A', 'raw forecast, Euclidean cost', COL['A']), ('DOO', 'corrected forecast, slow-feature cost; both fitted on the original layout', COL['D']),
        ('D{h}O', 'same, correction refitted on the new layout', COL['B']), ('DO{h}', 'same, slow features refitted', COL['C']), ('D{h}{h}', 'same, both refitted', COL['top'])]
for ax, m, tag in zip(axes, ('3073', '3074'), 'bc'):
    for gi, h in enumerate('UL'):
        for j, (arm, label, color) in enumerate(ARMS):
            mean, lo, hi = VAL[f't.{m}.{h}.' + arm.format(h=h)]; x = gi + (j - 2) * .16
            ax.bar(x, 100 * mean, .15, color=color, label=label if gi == 0 else None)
            ax.errorbar(x, 100 * mean, yerr=[[100 * (mean - lo)], [100 * (hi - mean)]], fmt='none', ecolor='k', elinewidth=.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['11 px', '126 px']); ax.set_xlabel('door displacement'); ax.set_title(f'({tag}) seed {m}', loc='left')
axes[0].set_ylabel('success (%)')
h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, loc='lower center', ncol=2, bbox_to_anchor=(.5, -.34), columnspacing=1.2, handlelength=1.2, labelspacing=.25)
fig.savefig(OUT / 'fig/transfer.pdf', bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---------------------------------------------------------------- figure 3: partial correction, success versus first-decision regret
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.15), gridspec_kw=dict(wspace=.28))
PART = [('CO', 'C', 'none', COL['C']), ('rest4', 'rest4', 'all but\nslowest 4', COL['rnd']), ('top4', 'top4', 'slowest 4\nonly', COL['top']), ('DOO', 'D', 'all 192', COL['D'])]
for gi, m in enumerate(('3073', '3074')):
    for j, (arm, reg, label, color) in enumerate(PART):
        x = j + (gi - .5) * .36; hatch = None if gi == 0 else '///'
        mean, lo, hi = VAL[f't.{m}.O.{arm}']
        axes[0].bar(x, 100 * mean, .34, color=color, hatch=hatch, edgecolor='white', lw=0); axes[0].errorbar(x, 100 * mean, yerr=[[100 * (mean - lo)], [100 * (hi - mean)]], fmt='none', ecolor='k', elinewidth=.7)
        mean, lo, hi = VAL[f'f.{m}.regret_{reg}']
        axes[1].bar(x, mean, .34, color=color, hatch=hatch, edgecolor='white', lw=0); axes[1].errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt='none', ecolor='k', elinewidth=.7)
for ax in axes:
    ax.set_xticks(range(4)); ax.set_xticklabels([p_[2] for p_ in PART]); ax.set_xlabel('forecast directions that receive the correction')
axes[0].set_ylabel('episode success (%)'); axes[1].set_ylabel('regret after one decision')
axes[0].set_title('(a) whole episode: higher is better', loc='left'); axes[1].set_title('(b) first decision: lower is better', loc='left')
axes[0].bar(0, 0, color='#777777', label='seed 3073'); axes[0].bar(0, 0, color='#777777', hatch='///', edgecolor='white', lw=0, label='seed 3074'); axes[0].legend(frameon=False, loc='upper left')
fig.savefig(OUT / 'fig/partial.pdf', bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---------------------------------------------------------------- appendix figures
fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.9), gridspec_kw=dict(wspace=.36))
xs = [25 * b + 25 for b in range(9)]
for arm, label, color, ls in (('A', 'raw, Euclidean', COL['A'], '-'), ('B', 'corrected, Euclidean', COL['B'], '-'), ('C', 'raw, slow-feature', COL['C'], '-'), ('D', 'corrected, slow-feature', COL['D'], '-')):
    axes[0].plot([x + 12.5 for x in xs], [100 * VAL[f'r.band150_all.{x}.{arm}'][0] for x in xs], color=color, marker='o', ms=2.5, label=label)
axes[0].set_xlabel('path length to goal (px)'); axes[0].set_ylabel('success (%)'); axes[0].set_title('(a) success by distance', loc='left')
v = [VAL[f'r.band150_all.{x}.I'] for x in xs]
axes[1].errorbar([x + 12.5 for x in xs], [100 * q[0] for q in v], yerr=[[100 * (q[0] - q[1]) for q in v], [100 * (q[2] - q[0]) for q in v]], color=COL['I'], marker='D', ms=3, elinewidth=.7)
axes[1].axhline(0, color='k', lw=.6); axes[1].set_xlabel('path length to goal (px)'); axes[1].set_ylabel('interaction $I$ (pp)'); axes[1].set_title('(b) interaction by distance', loc='left')
ns = [8, 16, 32, 64, 128, 256, 512, 1024]
for arm, label, color in (('B', None, COL['B']), ('D', None, COL['D'])):
    v = [VAL[f'r.size_avg.{n}.{arm}'] for n in ns]
    axes[2].errorbar(ns, [100 * q[0] for q in v], yerr=[[100 * (q[0] - q[1]) for q in v], [100 * (q[2] - q[0]) for q in v]], color=color, marker='o', ms=2.5, elinewidth=.7, label=label)
for arm, color in (('A', COL['A']), ('C', COL['C'])): axes[2].axhline(100 * VAL[f'r.size_avg.8.{arm}'][0], color=color, ls='--', lw=.8)
axes[2].set_xscale('log', base=2); axes[2].set_xticks(ns); axes[2].set_xticklabels([str(n) for n in ns], rotation=45); axes[2].set_xlabel('calibration pairs'); axes[2].set_ylabel('success (%)')
axes[2].set_title('(c) success by calibration size', loc='left')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, -.27), columnspacing=1.4)
fig.savefig(OUT / 'fig/extras.pdf', bbox_inches='tight', pad_inches=.02); plt.close(fig)

print('numbers', len(NUM), 'point estimates rechecked from per-episode files', checked)
