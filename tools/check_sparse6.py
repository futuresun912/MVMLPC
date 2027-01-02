"""Validate TR and CP support changes, objectives and predictions against V5."""
from statistics import median

import numpy as np

from audit import BASE, read
from check_packed import RESULTS, paired


def summarize(fmt, rows):
    def values(field):
        return np.array([float(r[field]) for r in rows.values()])

    for block in ('b_', 'full_'):
        size = values(block+'size').sum()
        counts = [values(block+k).sum() for k in ('nnz', 'sparse_nnz')]
        print(fmt, block, 'zeros', *(f'{1-x/size:.6%}' for x in counts))
    drop = 1-values('new_objective')/values('objective')
    cost = values('sparse_cpu_s')/(values('fit_cpu_s')+values('design_cpu_s'))
    print(fmt, 'objective decreases', sum(drop > 0), 'median decrease', median(drop),
          'active rows', int(values('active_after').sum()), 'median extra CPU fraction', median(cost))


def check():
    if not __debug__:
        raise SystemExit('Enable assertions')
    data = read(RESULTS/'sparse6.csv')
    base = read(RESULTS/'press_fits.csv')
    sizes = paired(read(RESULTS/'press_cpu.csv'))
    assert len(data) == 2*len(sizes)
    designs = {}
    for fmt in ('TR', 'CP'):
        ref = paired([r for r in base if r['format'] == fmt and r['model'] == r['protocol'] == 'press'])
        rows = paired([r for r in data if r['format'] == fmt])
        for key, r in rows.items():
            assert all(np.isfinite(float(v)) for k, v in r.items() if k not in ('dataset', 'format'))
            assert int(r['n_train']) == int(sizes[key]['n_train'])
            assert int(r['width'])*int(r['n_train']) == int(r['b_size'])
            active = int(r['active_before'])
            assert 0 <= active == int(r['active_after']) <= int(r['n_train'])
            assert active <= int(r['b_sparse_nnz']) <= int(r['b_nnz']) <= int(r['b_size'])
            assert int(r['b_size']) < int(r['full_size'])
            assert int(r['b_nnz']) <= int(r['full_nnz']) <= int(r['full_size'])
            removed = int(r['b_nnz'])-int(r['b_sparse_nnz'])
            assert removed == int(r['full_nnz'])-int(r['full_sparse_nnz'])
            obj, new = float(r['objective']), float(r['new_objective'])
            assert 0 <= float(r['loss']) <= obj and 0 <= float(r['new_loss']) <= new <= obj
            assert (removed > 0) == (new < obj)
            np.testing.assert_allclose(obj, float(ref[key]['final']), rtol=1e-10, atol=1e-10)
            for q in BASE+['gain']:
                np.testing.assert_allclose(float(r[q]), float(ref[key][q]), rtol=1e-10, atol=1e-10)
            assert all(0 <= float(r[k]) <= 1e-10 for k in ('map_error', 'moment_error'))
            assert all(float(r[k]) == 0 for k in ('test_max_diff', 'test_flips', 'val_max_diff', 'val_flips'))
            assert all(float(r[k+'_cpu_s']) > 0 for k in ('design', 'fit', 'sparse'))
            assert designs.setdefault(key, r['design_cpu_s']) == r['design_cpu_s']
        summarize(fmt, rows)
    print('PASS 50 TR and CP sparsification records')


if __name__ == '__main__':
    check()
