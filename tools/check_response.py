"""Verify V4 timing records, pruning, and additional fold rotations offline."""
from itertools import product

import numpy as np

from adaptive_report import BASE, FORMATS, TASKS, describe, read
from check_packed import RESULTS, paired, check_masks


def table(file):
    return read(RESULTS/(file+'.csv'))


def verify_ratio(r, before, after, ratio):
    x, y = float(r[before]), float(r[after])
    assert x > 0 and y > 0
    np.testing.assert_allclose(x/y, float(r[ratio]), rtol=1e-9)


def matched_fits():
    designs = paired(table('speed4'))
    for r in designs.values():
        assert int(r['flips']) == 0 and float(r['max_score_diff']) < 1e-8
        assert int(r['fast_first']) == int(r['split']) % 2
        assert float(r['max_gcv_diff']) < 1e-9
        assert max(float(r['max_'+k+'_design_diff']) for k in ('train', 'val')) < 1e-8
        verify_ratio(r, 'design_cpu', 'fast_design_cpu', 'design_ratio')
        verify_ratio(r, 'fit_cpu', 'fast_fit_cpu', 'fit_ratio')
    fixed = table('compiled_cpu')
    assert len(fixed) == 30
    assert {(r['dataset'], int(r['pair'])) for r in fixed} == set(product(TASKS, range(1, 7)))
    for r in fixed:
        assert int(r['split']) == 1 and r['format'] == 'TT'
        assert r['first'] == ('stream' if int(r['pair']) % 2 else 'compiled')
        for prefix in ('', 'strict_'):
            assert float(r[prefix+'max_score_diff']) < 1e-10
        assert int(r['decision_changes']) == int(r['strict_changes']) == 0
        verify_ratio(r, 'stream_cpu_s', 'compiled_cpu_s', 'speedup')
    print('Same-model speedups, fit and inference',
          np.median([float(r['fit_ratio']) for r in designs.values()]),
          np.median([float(r['speedup']) for r in fixed]))


def additional_folds():
    rows = table('response_folds')
    keys = ('emotions', 'plant', 'scene')
    sizes = dict(zip(keys, (593, 978, 2407)))
    data = {(r['dataset'], int(r['repeat']), int(r['fold']), r['format'], r['model']): r
            for r in rows}
    assert len(rows) == len(data) == 270
    for name in keys:
        for repeat, arm in product((1, 2), FORMATS):
            counts = np.zeros(3, dtype=int)
            for fold in range(1, 6):
                group = [data[name, repeat, fold, arm, a]
                         for a in ('response', 'linear', 'noLocal')]
                assert float(group[2]['gain']) == 0
                columns = ('n_train', 'n_validation', 'n_test')
                sizes_fold = [int(group[0][k]) for k in columns]
                counts += sizes_fold
                for r in group:
                    assert int(r['seed']) == 912200+repeat
                    assert [int(r[k]) for k in columns] == sizes_fold and sum(sizes_fold) == sizes[name]
                    assert 0 <= float(r['gain']) <= 16
                    assert all(0 <= float(r[q]) <= 1 for q in BASE)
            np.testing.assert_array_equal(counts, sizes[name]*np.array([3, 1, 1]))
        for ctrl in ('linear', 'noLocal'):
            gaps = [[float(r[q])-float(data[n, rep, fold, arm, ctrl][q]) for q in BASE]
                    for (n, rep, fold, arm, a), r in data.items() if a == 'response' and n == name]
            print(name, 'vs', ctrl, describe(np.mean(gaps, axis=1)), np.mean(gaps, axis=0))
    for ctrl in ('linear', 'noLocal'):
        gaps = np.array([[float(r[q])-float(data[n, rep, fold, arm, ctrl][q]) for q in BASE]
                         for (n, rep, fold, arm, a), r in sorted(data.items()) if a == 'response'])
        gaps = gaps.reshape(3, 2, 5, len(FORMATS), len(BASE))
        print('Fold means vs', ctrl, describe(gaps.mean(axis=(1, 2)).ravel()),
              'by rotation', gaps.mean(axis=(0, 2, 3, 4)))


def structure(current, file='response_structure'):
    rows = table(file)
    fits = {p: paired([r for r in rows if r['penalty'] == p]) for p in ('exclusive', 'ridge')}
    assert len(rows) == 2*len(current)
    for key in current:
        e, f = [a[key] for a in fits.values()]
        np.testing.assert_allclose(float(e['initial_objective']), float(f['initial_objective']),
                                   rtol=1e-10, atol=1e-10)
        for q in BASE+['gain']:
            np.testing.assert_allclose(float(e[q]), float(current[key][q]), atol=1e-11, rtol=1e-10)
        for r in (e, f):
            assert 0 <= float(r['final_objective']) <= float(r['initial_objective'])
            assert 0 < int(r['active_rows']) <= int(r['rows'])
            assert 1 <= int(r['sweeps']) <= (2 if key[0] in ('pascal07', 'mirflickr') else 4)
            for b in ('a', 'b', 'c'):
                assert 0 <= int(r[b+'_nnz']) <= int(r[b+'_size']) == int(e[b+'_size'])
            for prefix in ('', 'additive_'):
                assert all(0 <= float(r[prefix+q]) <= 1 for q in BASE)
    for penalty, data in fits.items():
        sizes = np.array([[int(r[b+'_size']) for b in 'abc'] for r in data.values()])
        nnz = np.array([[int(r[b+'_nnz']) for b in 'abc'] for r in data.values()])
        print(penalty, 'pooled zero fractions A,B,C', 1-nnz.sum(0)/sizes.sum(0),
              'all', 1-nnz.sum()/sizes.sum(),
              'inactive rows', sum(int(r['rows'])-int(r['active_rows']) for r in data.values()))
    for penalty, prefix in [('ridge', ''), ('exclusive', 'additive_')]:
        effects = [np.mean([float(fits['exclusive'][n, s][q])-float(fits[penalty][n, s][prefix+q])
                            for s in range(1, 6)]) for n in TASKS for q in BASE]
        print('TT vs', prefix or penalty, describe(effects))


def end_to_end():
    current = paired([r for r in table('response_fits')
                      if r['protocol'] == 'response' and r['arm'] == 'TT'])
    previous = paired([r for r in table('adaptive_fits')
                       if r['protocol'] == 'adaptive' and r['arm'] == 'TT'])
    check_masks('response_pruning.csv', current)
    structure(current)
    cpu = paired(table('response_cpu'))
    for key, r in cpu.items():
        order = (TASKS.index(key[0])*5 + key[1]-1) % 2
        assert r['fit_first'] == r['pair1_first'] == ('v3', 'v4')[order]
        assert all(int(r[k+'_mex']) in (0, 1) for k in ('chain', 'prox', 'counts', 'rbf', 'sym', 'lift'))
        assert float(r['v4_max_score_diff']) < 1e-10 and int(r['v4_decision_changes']) == 0
        for version, fit in [('v3', previous), ('v4', current)]:
            np.testing.assert_allclose(float(r[version+'_gain']), float(fit[key]['gain']),
                                       rtol=1e-9, atol=1e-10)
            raw = [float(r[f'{version}_pair{i}_s']) for i in range(1, 5)]
            assert min(raw) > 0
            np.testing.assert_allclose(np.median(raw), float(r[version+'_predict_cpu_s']))
        for action in ('fit', 'predict'):
            verify_ratio(r, 'v3_'+action+'_cpu_s', 'v4_'+action+'_cpu_s', action+'_speedup')
    for action in ('fit', 'predict'):
        values = [float(r[action+'_speedup']) for r in cpu.values()]
        totals = [sum(float(r[v+'_'+action+'_cpu_s']) for r in cpu.values()) for v in ('v3', 'v4')]
        print(action, 'median', np.median(values), 'faster', sum(v > 1 for v in values),
              'totals', totals)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    matched_fits()
    additional_folds()
    end_to_end()
    print('PASS V4 deployment and sensitivity checks')
