"""Audit V6 penalty controls, conditional interactions and exact sparsity."""
from itertools import product

import numpy as np

from press_report import BASE, FORMATS, RESULTS, SPLITS, TASKS, describe, key_by, read

PAIRS = ('exclusive', 'ridge')
KEY = ('dataset', 'split', 'format')


def close(x, y):
    np.testing.assert_allclose(float(x), float(y), atol=1e-10, rtol=1e-9)


def validate():
    models = key_by(read(RESULTS/'structure7.csv'), KEY+('penalty',))
    ref = key_by([r for r in read(RESULTS/'shrink_direct.csv')
                  if r['protocol'] == 'press'], KEY)
    tt = key_by(read(RESULTS/'press_structure.csv'), ('dataset', 'split', 'penalty'))
    other = key_by(read(RESULTS/'sparse6.csv'), KEY)
    keys = set(product(TASKS, map(str, SPLITS), FORMATS))
    assert keys == set(ref)
    assert set(models) == {k+(p,) for k in keys for p in PAIRS}
    for key in sorted(keys):
        dataset, split, fmt = key
        e, r = [models[key+(p,)] for p in PAIRS]
        close(e['lambda1'], .03)
        close(e['lambda2'], .2)
        for q in ['initial_c_cost', 'initial_ab_cost', 'initial_objective']:
            close(e[q], r[q])
        for q in list(BASE)+['gain']:
            close(e[q], ref[key][q])
        for q in ['initial', 'final']:
            close(e[q+'_objective'], ref[key][q])
        if fmt != 'TT':
            for field in ('size', 'nnz'):
                assert sum(int(e[b+'_'+field]) for b in 'abc') == int(other[key]['full_'+field])
        for row in (e, r):
            assert 0 <= float(row['reference_error']) < 1e-9
            assert 1 <= int(row['sweeps']) <= (2 if dataset in ('mirflickr', 'pascal07') else 4)
            assert 0 <= float(row['final_objective']) <= float(row['initial_objective'])
            cost = float(row['initial_c_cost']) + float(row['initial_ab_cost'])
            assert 0 < cost <= float(row['initial_objective'])
            assert min(float(row[q]) for q in ('initial_c_cost', 'initial_ab_cost', 'lambda1', 'lambda2')) > 0
            assert 0 < int(row['active_rows']) <= int(row['rows']) == int(e['rows'])
            assert all(0 <= float(row[q]) <= 16 for q in ('gain', 'additive_gain'))
            for b in 'abc':
                assert 0 <= int(row[b+'_nnz']) <= int(row[b+'_size']) == int(e[b+'_size'])
            for prefix in ('', 'fixed_', 'additive_'):
                assert all(0 <= float(row[prefix+q]) <= 1 for q in BASE)
            if fmt == 'TT':
                # V5 used the same frozen gain for the additive readout.
                old = tt[dataset, split, row['penalty']]
                for q in ('lambda1', 'lambda2', 'gain', 'initial_objective', 'final_objective', 'auc'):
                    close(row[q], old[q])
                close(row['fixed_auc'], old['additive_auc'])
    return models


def summarize(models):
    for fmt, penalty in product(FORMATS, PAIRS):
        rows = [r for r in models.values() if r['format'] == fmt and r['penalty'] == penalty]
        size, nnz = [sum(int(r[b+'_'+key]) for r in rows for b in 'abc') for key in ('size', 'nnz')]
        active = sum(int(r['active_rows']) for r in rows)
        total = sum(int(r['rows']) for r in rows)
        print(fmt, penalty, 'pooled zero fraction', 1-nnz/size, 'active rows', active, '/', total)
    # Four metrics, five splits per mean. Do not treat splits as independent datasets.
    for full, control, cut in [('exclusive', 'ridge', ''), ('exclusive', 'exclusive', 'fixed_'),
                               ('exclusive', 'exclusive', 'additive_'), ('ridge', 'ridge', 'fixed_'),
                               ('ridge', 'ridge', 'additive_')]:
        gaps = []
        for n, fmt, split in product(TASKS, FORMATS, SPLITS):
            a, b = [models[n, str(split), fmt, p] for p in (full, control)]
            gaps.append([float(a[q])-float(b[cut+q]) for q in BASE])
        delta = np.array(gaps).reshape(len(TASKS), len(FORMATS), len(SPLITS), len(BASE)).mean(axis=2)
        print(full, 'vs', control, cut or 'full', describe(delta))
        for i, fmt in enumerate(FORMATS):
            print(' ', fmt, describe(delta[:, i]))
        by_task = delta.mean(axis=(1, 2))
        print(' ', TASKS, by_task)
        # Descriptive sensitivity only. Neither the splits nor the formats
        # constitute independent draws from a population of datasets.
        if len(by_task) > 1:
            omitted = (by_task.sum()-by_task)/(len(by_task)-1)
            print('  leave-one-dataset-out range', omitted.min(), omitted.max())
        print(' ', BASE, delta.mean(axis=(0, 1)))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    summarize(validate())
    print('PASS 75 matched penalty pairs, 150 additive checks at each gain policy')
