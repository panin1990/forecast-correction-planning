"""Rebuild replay and both tables from tracked inputs, leaving originals untouched."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import factor_stats
import stats
from replay import MODELS, ROOT, actions, inputs, replay, step


def check_fresh(archive, prefix, name):
    labels = list('ABCDEFGH') if prefix == 'factor' else ['A', 'B', 'C', 'D', 'CD', 'DC', 'E', 'F']
    folder = ROOT / 'factor' if prefix == 'factor' else ROOT
    expected = np.genfromtxt(folder / f'fresh{name}.csv', names=True, delimiter=',')
    assert expected.dtype.names == tuple(labels)
    choices = archive[f'{prefix}_{name}']
    xy = archive['xy']
    pos = np.repeat(xy[:, 0, None], len(labels), 1)
    hit = np.zeros(pos.shape[:2], bool)
    crossed = hit.copy()
    before, after = [np.array(['ABCDEFGH'.index(k[index]) for k in labels]) for index in (0, -1)]
    for t in range(6):
        i, j = np.where(~hit)
        assert (choices[t][hit] == -1).all()
        assert ((choices[t, i, j] >= 0) & (choices[t, i, j] < 64)).all()
        policy = np.where(crossed[i, j], after[j], before[j])
        picks = choices[t, i, j, policy]
        a = actions(841100 + t)[i, picks]
        for delta in a.transpose(1, 0, 2):
            pos[i, j] = step(pos[i, j], delta)
            crossed[i, j] |= (~hit[i, j]) & ((pos[i, j, 0] < 112) != (xy[i, 0, 0] < 112))
            hit[i, j] |= np.linalg.norm(pos[i, j] - xy[i, 1], axis=1) < 16
    np.testing.assert_array_equal(hit, np.column_stack([expected[k] for k in labels]))
    print(prefix, name, ' '.join(labels), hit.sum(0))


def compare(output, filename):
    def rows(folder):
        with (folder / filename).open(newline='') as fp:
            return list(csv.reader(fp))
    actual, expected = rows(output), rows(ROOT)
    assert actual[0] == expected[0] and len(actual) == len(expected)
    for x, y in zip(actual[1:], expected[1:]):
        assert x[:2] == y[:2] and len(x) == len(y) == len(expected[0])
        np.testing.assert_allclose(np.array(x[2:], float), np.array(y[2:], float),
                                   rtol=0, atol=.00101, equal_nan=False, err_msg=str(y[:2]))
    print(filename, len(actual) - 1, 'rows OK')


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled (no -O)')
    with np.load(ROOT / 'choices.npz', allow_pickle=False) as archive:
        for name in MODELS:
            check_fresh(archive, 'factor', name)
            if name in MODELS[:2]:
                check_fresh(archive, 'fresh', name)
                switches = np.genfromtxt(ROOT / f'switch{name}.csv', names=True, delimiter=',')
                assert switches.dtype.names == tuple('AA BB CC DD AD DA CD DC B1 D1 B2 D2'.split())
                data = np.column_stack([switches[k] for k in switches.dtype.names])
                assert np.isin(data, [0, 1]).all()
                np.testing.assert_array_equal(data[:, :4], inputs(name, 2)[1])
                print('switch', name, data.sum(0).astype(int))
    with TemporaryDirectory(dir=ROOT) as tmp:
        output = Path(tmp)
        replay(output)
        stats.calculate(data=output, output=output)
        factor_stats.calculate(output=output)
        for filename in ('estimates.csv', 'factor_estimates.csv'):
            compare(output, filename)


if __name__ == '__main__':
    main()
