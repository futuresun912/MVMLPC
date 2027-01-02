"""Audit the paired threshold ablations against V6 on validation halves."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

from check_shrink6 import DATASETS, FORMATS, METRICS

RESULTS = Path(__file__).resolve().parents[1] / 'results'
RULES = ('pooled', 'v6', 'hard', 'f1', 'temp8', 'temp32', 'weight5', 'weightCap', 'v7')


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    index = {(r['dataset'], int(r['split']), r['format'], int(r['held_half']),
              r['weight_rule']): r for r in rows}
    assert len(index) == len(rows)
    return index


def check():
    samples = list(product(DATASETS, range(1, 6), FORMATS, (1, 2)))
    rows = read(RESULTS / 'calibration7.csv')
    old = read(RESULTS / 'shrink6_validation.csv')
    assert len(rows) == len(samples) * len(RULES)
    values = np.empty((len(samples), len(RULES), 4))
    for i, key in enumerate(samples):
        name, _, _, half = key
        n = DATASETS[name]
        base = old[key + ('pooled',)]
        for j, tag in enumerate(RULES):
            r = rows[key + (tag,)]
            assert int(r['n_evaluation']) == (n + 2 - half) // 2
            assert int(r['n_calibration']) + int(r['n_evaluation']) == n
            assert 0 <= float(r['gain']) <= 16
            for field in ('gain', 'auc'):
                assert abs(float(r[field]) - float(base[field])) < 1e-12
            values[i, j] = [float(r[m]) for m in METRICS]
            if tag in ('pooled', 'v6'):
                ref = old[key + ('pooled' if tag == 'pooled' else 'n256',)]
                assert np.max(abs(values[i, j] - [float(ref[m]) for m in METRICS])) < 1e-12
    assert np.all((0 <= values) & (values <= 1))
    paired = values.reshape(len(DATASETS), 5, len(FORMATS), 2, len(RULES), 4)
    delta = paired - paired[..., 1:2, :]
    print('Changes from V6 by metric', METRICS)
    for tag, effect in zip(RULES, delta.mean(axis=(0, 1, 2, 3))):
        print(tag, 'mean', effect.mean(), 'metrics', effect)
    for name, block in zip(DATASETS, delta[..., -1, :]):
        print(name, 'mean', block.mean(), 'metrics', block.mean(axis=(0, 1, 2)))
    print('PASS', len(rows), 'validation records including', 2 * len(samples), 'V6 controls')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    check()
