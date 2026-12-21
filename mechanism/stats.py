"""Task-clustered estimates for replay, switches and the first fresh run."""
import csv

import numpy as np

from replay import MODELS, ROOT, replay


def calculate(data=ROOT, output=ROOT):
    rng = np.random.default_rng(22012026)
    counts = rng.multinomial(600, np.full(600, 1 / 600), size=10000).astype('f')
    rows = []

    def report(tag, k, v, den=None, scale=100):
        if den is None:
            den = np.ones(600)
        assert len(v) == len(den) == 600
        a = scale * v.sum() / den.sum()
        b = scale * (counts @ v.astype('f')) / (counts @ den.astype('f'))
        lo, hi = np.percentile(b, [2.5, 97.5])
        rows.append([tag, k, int(den.sum()), a, lo, hi])

    def contrast(tag, x, extra=''):
        for k, v in x.items():
            report(tag, k, v)
        for pair in ('D-A D-C B-A D-B ' + extra).split():
            a, b = pair.split('-')
            report(tag, pair, x[a] - x[b])
        report(tag, 'interaction', x['D'] - x['C'] - x['B'] + x['A'])

    for n in MODELS:
        for study in ((2, 3) if n in MODELS[:2] else (2,)):
            tag = f'{study}_{n}'
            with np.load(data / f'replay{study}_{n}.npz') as z:
                for key in ['crossed', 'hit', 'available']:
                    y = z[key].astype(float) * z['opposite'][:, None]
                    contrast(tag + '_' + key, dict(zip('ABCD', y.T)))
                if study == 3:
                    continue
                s = z['states']
            s = s[s[:, 3] == 1]
            for source in range(4):
                t = s[s[:, 1] == source]
                ix = t[:, 0].astype(int)
                for stage, mask, start in [
                    ('first', t[:, 2] == 0, 15),
                    ('cross', (t[:, 4] == 0) & (t[:, 5] == 1), 7),
                    ('finish', (t[:, 4] == 1) & (t[:, 6] == 1), 11),
                ]:
                    den = np.bincount(ix[mask], minlength=600)
                    x = dict(zip('ABCD', t[:, start:start + 4].T))
                    a, b, c, d = x.values()
                    x.update({'D-C': d - c, 'D-A': d - a, 'interaction': d - c - b + a})
                    for k, v in x.items():
                        sums = np.bincount(ix[mask], weights=v[mask], minlength=600)
                        report(f'{tag}_{stage}_{"ABCD"[source]}', k, sums, den,
                               1 if start == 15 else 100)
        if n not in MODELS[:2]:
            continue
        for prefix in ['switch', 'fresh']:
            y = np.genfromtxt(ROOT / f'{prefix}{n}.csv', delimiter=',', names=True)
            x = {k: y[k] for k in y.dtype.names}
            tag = f'{prefix}_{n}'
            if prefix == 'switch':
                for k in 'ABCD':
                    x[k] = x.pop(k + k)
                for r in '12':
                    contrast(tag + '_fit' + r, dict(A=x['A'], B=x['B' + r], C=x['C'], D=x['D' + r]))
            extra = 'D-E D-F E-C F-C' if prefix == 'fresh' else 'AD-A DA-A D-AD D-DA'
            contrast(tag, x, 'CD-C D-DC DC-C D-CD ' + extra)
            report(tag, 'before', ((x['D'] - x['CD']) + (x['DC'] - x['C'])) / 2)
            report(tag, 'after', ((x['D'] - x['DC']) + (x['CD'] - x['C'])) / 2)
    with (output / 'estimates.csv').open('w', newline='') as fp:
        w = csv.writer(fp, lineterminator='\n')
        w.writerow(['sample', 'metric', 'denominator', 'mean', 'lo95', 'hi95'])
        w.writerows([[*r[:3], *[round(v, 3) for v in r[3:]]] for r in rows])


if __name__ == '__main__':
    replay()
    calculate()
