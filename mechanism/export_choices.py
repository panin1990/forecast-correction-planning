"""Export only task coordinates and candidate indices from local inference logs."""
from pathlib import Path

import numpy as np

ROOT = Path('mechanism')
MODELS = ('3073', '3074', '3072', 'lewm')


def compact(blocks):
    x = np.stack(blocks)
    assert x.min() >= -1 and x.max() < 64 and x.dtype.kind == 'i'
    return x.astype(np.int8)


def export():
    arrays = {}
    for n in MODELS:
        blocks = []
        for t in range(6):
            with np.load(f'night/runs/{n}/s{t}.npz') as z:
                # Scores contain one row per distinct (task, state). Expand the
                # deduplicated rows onto all live source policies for replay.
                ids = z['ids']
                choices = np.full((600, 4, 4), -1)
                choices[ids >= 0] = z['scores'].argmin(2)[ids[ids >= 0]]
                assert np.array_equal(choices.diagonal(axis1=1, axis2=2), z['picks'])
                blocks.append(choices)
        arrays[f's2_{n}'] = compact(blocks)
        if n in MODELS[:2]:
            blocks = []
            for t in range(6):
                with np.load(f'night/transfer/cache/{n}O_{t}.npz') as z:
                    columns = [list(z['names']).index(k) for k in ('A', 'BO', 'CO', 'DOO')]
                    blocks.append(z['picks'][:, columns])
            arrays[f's3_{n}'] = compact(blocks)
        for prefix in (['fresh', 'factor'] if n in MODELS[:2] else ['factor']):
            folder = ROOT if prefix == 'fresh' else ROOT / 'factor'
            blocks = []
            for t in range(6):
                with np.load(folder / f'fresh{n}_{t}.npz') as z:
                    xy = z['xy']
                    assert np.array_equal(arrays.setdefault('xy', xy), xy)
                    assert ''.join(z['labels']) == ('ABCDCDDCEF' if prefix == 'fresh' else 'ABCDEFGH')
                    blocks.append(z['allchoice'])
            arrays[f'{prefix}_{n}'] = compact(blocks)
    np.savez_compressed(ROOT / 'choices.npz', **arrays)


if __name__ == '__main__':
    export()
