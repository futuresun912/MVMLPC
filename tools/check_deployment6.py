"""Check paired end-to-end CPU measurements and supplementary partitions."""
from itertools import product

import numpy as np

from check_packed import paired
from press_report import BASE, FORMATS, RESULTS, SPLITS, TASKS, describe, key_by, read


def cpu():
    rows = paired(read(RESULTS/'shrink_cpu.csv'))
    direct = paired([r for r in read(RESULTS/'shrink_direct.csv')
                     if r['protocol'] == 'press' and r['format'] == 'TT'])
    times = []
    for key in product(TASKS, SPLITS):
        r, ref = rows[key], direct[key]
        assert int(r['v6_first']) == (key[1]+1) % 2
        assert 0 <= float(r['score_diff']) < 1e-9 and int(r['common_rule_changes']) == 0
        assert int(r['v5_bytes']) == int(r['v6_bytes']) > 0
        for q in BASE:
            np.testing.assert_allclose(float(r[q]), float(ref[q]), atol=1e-11, rtol=0)
        for v in (5, 6):
            np.testing.assert_allclose(float(r['gain'+str(v)]), float(ref['gain']),
                                       rtol=1e-9, atol=1e-10)
        runs = np.array([[float(r[f'v{v}_s{i}']) for v in (5, 6)] for i in (1, 2)])
        assert np.isfinite(runs).all() and np.min(runs) > 0
        np.testing.assert_allclose(runs[:, 0].sum()/runs[:, 1].sum(), float(r['speedup']))
        times.append(runs)
    x = np.array(times)
    for label, values in [('pair 1', x[:, 0]), ('pair 2', x[:, 1]), ('both', x.sum(1))]:
        a, b = values.T
        print(label, 'median', np.median(a/b), 'faster', sum(a > b), 'CPU seconds',
              a.sum(), b.sum(), 'fraction saved', 1-b.sum()/a.sum())
    for name, block in zip(TASKS, x.reshape(5, 5, 2, 2)):
        a, b = block.sum(1).T
        print(name, 'median', np.median(a/b), 'faster', sum(a > b), 'CPU seconds', a.sum(), b.sum())
    print('maximum score difference vs V5', max(float(r['score_diff']) for r in rows.values()))


def partitions(external):
    if external:
        sizes = {'emodb535': 535, 'yahoo8': 8157}
        models = ('press', 'response', 'off')
        rows = read(RESULTS/'shrink_external.csv')
        repeats = (1,)
        fields = ('dataset', 'fold', 'format', 'model')
        original = key_by(read(RESULTS/'press_external.csv'), fields)
    else:
        sizes = {'emotions': 593, 'plant': 978, 'scene': 2407}
        models = ('press', 'response', 'off', 'uncorrected', 'previous')
        rows = read(RESULTS/'shrink_folds.csv')
        repeats = (1, 2)
    index = {(r['dataset'], int(r.get('repeat', 1)), int(r['fold']), r['format'], r['model']): r
             for r in rows}
    assert len(index) == len(rows) and set(index) == set(product(sizes, repeats, SPLITS, FORMATS, models))
    groups = {}
    for n, rep, fmt, model in product(sizes, repeats, FORMATS, models):
        counts = np.zeros(3, dtype=int)
        for k in SPLITS:
            row = index[n, rep, k, fmt, model]
            sizes_k = [int(row['n_'+s]) for s in ('train', 'validation', 'test')]
            assert sizes_k == groups.setdefault((n, rep, k), sizes_k)
            assert sum(sizes_k) == sizes[n] and min(sizes_k) > 0
            counts += sizes_k
            if external:
                old = original[tuple(row[key] for key in fields)]
            else:
                assert int(row['seed']) == 912400+rep
                old = index[n, rep, k, fmt, 'previous' if model == 'press' else model]
            for q in ('auc', 'gain'):
                np.testing.assert_allclose(float(row[q]), float(old[q]), rtol=0, atol=1e-12)
            assert 0 <= float(row['gain']) <= (0 if model == 'off' else 16)
            assert all(0 <= float(row[q]) <= 1 for q in BASE)
        np.testing.assert_array_equal(counts, np.array([3, 1, 1])*sizes[n])
    for arm in ('previous', 'off', 'response') + (() if external else ('uncorrected',)):
        delta = []
        for n, rep, k, fmt in product(sizes, repeats, SPLITS, FORMATS):
            current = index[n, rep, k, fmt, 'press']
            if external and arm == 'previous':
                control = original[n, str(k), fmt, 'press']
            else:
                control = index[n, rep, k, fmt, arm]
            delta.append([float(current[q])-float(control[q]) for q in BASE])
        gap = np.array(delta).reshape(len(sizes), len(repeats), 5, 3, 4)
        print(list(sizes), 'vs', arm, describe(gap.mean(axis=(1, 2)).ravel()),
              'per task', gap.mean(axis=(1, 2, 3, 4)), 'per metric', gap.mean(axis=(0, 1, 2, 3)))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    cpu()
    partitions(False)
    partitions(True)
    print('PASS paired V6 timings and 540 additional held-out records')
