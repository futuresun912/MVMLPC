"""Verify the within-validation threshold comparison without raw data."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

DATASETS = {'emotions': 118, 'plant': 195, 'scene': 482, 'pascal07': 1992, 'mirflickr': 5000}
FORMATS = ('TT', 'TR', 'CP')
RULES = ('pooled', 'quarter', 'half', 'three_quarters', 'n128', 'n256', 'p12', 'p24', 'cap512')
METRICS = ('acc', 'auc', 'macro_f1', 'micro_f1')


def check():
    file = Path(__file__).resolve().parents[1]/'results'/'shrink6_validation.csv'
    with file.open() as stream:
        rows = list(csv.DictReader(stream))
    samples = list(product(DATASETS, range(1, 6), FORMATS, (1, 2)))
    index = {(r['dataset'], int(r['split']), r['format'], int(r['held_half']),
              r['weight_rule']): r for r in rows}
    assert len(index) == len(rows) == len(samples)*len(RULES)
    values = np.empty((len(samples), len(RULES), len(METRICS)))
    for i, key in enumerate(samples):
        name, _, _, half = key
        n = DATASETS[name]
        baseline = index[key+('pooled',)]
        for j, rule in enumerate(RULES):
            r = index[key+(rule,)]
            assert int(r['n_evaluation']) == (n+2-half)//2
            assert int(r['n_calibration'])+int(r['n_evaluation']) == n
            assert 0 <= float(r['gain']) <= 16
            assert r['gain'] == baseline['gain'] and r['auc'] == baseline['auc']
            values[i, j] = [float(r[m]) for m in METRICS]
    assert np.all((0 <= values) & (values <= 1))
    deltas = (values-values[:, :1]).reshape(len(DATASETS), 5, 3, 2, len(RULES), 4)
    effects = deltas.mean(axis=(1, 3))
    print('Within-validation changes from pooled cuts', METRICS)
    for j, rule in enumerate(RULES):
        x = effects[:, :, j]
        print(rule, 'mean', x.mean(), 'metrics', x.mean(axis=(0, 1)),
              'datasets', x.mean(axis=(1, 2)))
    j = RULES.index('n256')
    for name, x in zip(DATASETS, deltas[:, :, :, :, j]):
        split = x.mean(axis=(1, 2))
        print(name, 'metric changes', split.mean(axis=0), 'split wins', (split > 1e-12).sum(axis=0))
    print('PASS', len(rows), 'validation measurements across', len(RULES), 'weight rules')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    check()
