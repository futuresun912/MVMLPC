"""Audit V6 tiled vs V7 fused PRESS prediction on the first split."""
from itertools import product
import math
import numpy as np

from press_report import BASE, FORMATS, RESULTS, TASKS, read


def check():
    if not __debug__:
        raise SystemExit('Enable assertions')
    rows = read(RESULTS/'infer7.csv')
    ref = {(r['dataset'], r['format']): r for r in read(RESULTS/'shrink_direct.csv')
           if r['protocol'] == 'press' and int(r['split']) == 1}
    sizes = {r['dataset']: int(r['n_test']) for r in read(RESULTS/'press_cpu.csv')
             if int(r['split']) == 1}
    index = {(r['dataset'], r['format']): r for r in rows}
    assert len(rows) == len(index) == 15
    assert set(index) == set(ref) == set(product(TASKS, FORMATS))
    times = []
    for key in product(TASKS, FORMATS):
        name, fmt = key
        row, base = index[key], ref[key]
        assert int(row['split']) == 1 and int(row['n_test']) == sizes[name]
        assert int(row['batch_first']) == (TASKS.index(name)+FORMATS.index(fmt)) % 2
        assert int(row['calls']) == math.ceil(1200/sizes[name])
        assert float(row['strict_diff']) == int(row['strict_changes']) == 0
        assert int(row['decision_changes']) == 0 and 0 <= float(row['max_score_diff']) < 1e-10
        for field in BASE+['gain']:
            np.testing.assert_allclose(float(row[field]), float(base[field]), rtol=0, atol=1e-10)
        x = np.array([[float(row[f'{arm}_pair{i}']) for arm in ('tiled', 'batch')]
                      for i in range(1, 7)])
        assert np.isfinite(x).all() and x.min() > 0
        a, b = np.median(x, axis=0)
        np.testing.assert_allclose([float(row[k]) for k in ('tiled_cpu_s', 'batch_cpu_s', 'speedup')],
                                   [a, b, a/b], rtol=1e-10, atol=0)
        times.append(x)
    raw = np.asarray(times)
    a, b = np.median(raw, axis=1).T
    ratios = (a/b).reshape(len(TASKS), len(FORMATS))
    print('Median speedup', np.median(ratios), 'wins', sum(a > b), 'of', len(a))
    print('By task', dict(zip(TASKS, np.median(ratios, axis=1))))
    print('By format', dict(zip(FORMATS, np.median(ratios, axis=0))))
    print('Sum of median seconds per batch', a.sum(), b.sum(), 'ratio', a.sum()/b.sum())
    print('All pairs, unweighted seconds per batch', raw.sum(axis=(0, 1)))
    print('Maximum score discrepancy', max(float(r['max_score_diff']) for r in rows))
    print('PASS 90 timing pairs and 15 matching prediction records')


if __name__ == '__main__':
    check()
