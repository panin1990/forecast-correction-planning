"""Factorial contrasts on paired fresh-task outcomes."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def calculate(output=ROOT):
    rng = np.random.default_rng(841199)
    counts = rng.multinomial(600, np.full(600, 1 / 600), size=10000)
    rows = []
    for name in ['3073', '3074', '3072', 'lewm']:
        z = np.genfromtxt(ROOT / 'factor' / f'fresh{name}.csv', delimiter=',', names=True)
        assert z.dtype.names == tuple('ABCDEFGH') and len(z) == 600
        x = {k: z[k] for k in z.dtype.names}
        a, b, c, d, e, f, g, h = x.values()
        print(name, 'A:H successes:', [int(u.sum()) for u in x.values()])
        if name in ['3073', '3074']:
            base = np.genfromtxt(ROOT / f'fresh{name}.csv', delimiter=',', names=True)
            for k in 'ABCDEF':
                np.testing.assert_array_equal(base[k], x[k])
        effects = {
            'overall': d - c - b + a,
            'deviation_first': f - c - h + a,
            'shift_second': d - f - b + h,
            'shift_first': e - c - g + a,
            'deviation_second': d - e - b + g,
            'deviation_slow': f - c, 'deviation_euclid': h - a,
            'shift_slow': e - c, 'shift_euclid': g - a,
            'full_minus_deviation_slow': d - f, 'full_minus_deviation_euclid': b - h,
            'full_minus_shift_slow': d - e, 'full_minus_shift_euclid': b - g,
            'combination_baseline': d - a,
            'nonadditive_slow': d - f - e + c, 'nonadditive_euclid': b - h - g + a,
        }
        np.testing.assert_array_equal(effects['overall'], effects['deviation_first'] + effects['shift_second'])
        np.testing.assert_array_equal(effects['overall'], effects['deviation_second'] + effects['shift_first'])
        for k, v in {**x, **effects}.items():
            lo, hi = np.percentile(counts @ v / 6, [2.5, 97.5])
            rows.append([name, k, v.sum() / 6, lo, hi])
            if k in list(effects)[:5]:
                print(k, *np.round(rows[-1][2:], 1))
    with (output / 'factor_estimates.csv').open('w', newline='') as fp:
        w = csv.writer(fp, lineterminator='\n')
        w.writerow(['model', 'quantity', 'pp_or_percent', 'lo95', 'hi95'])
        w.writerows(rows)


if __name__ == '__main__':
    calculate()
