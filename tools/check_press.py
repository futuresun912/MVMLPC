"""Verify V5 timing pairs, support reductions and additional held-out studies."""
from itertools import product
import numpy as np

from check_packed import paired
from check_response import structure
from press_report import BASE, FORMATS, RESULTS, SPLITS, TASKS, describe, read


def table(name):
    return read(RESULTS/(name+'.csv'))


def close(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=1e-10, atol=1e-10)


def median(r, template, count):
    x = [float(r[template.format(i)]) for i in range(1, count+1)]
    assert min(x) > 0
    return np.median(x)


def times(old, new, reverse=False):
    name = 'press_reverse' if reverse else 'press_cpu'
    fits, frozen, total = [paired(table(n)) for n in ('fit5', 'infer5', name)]
    for idx, key in enumerate(product(TASKS, SPLITS)):
        f, z, r = fits[key], frozen[key], total[key]
        assert int(f['pairs']) == (4 if idx < 15 else 1)
        assert int(f['fast_first']) == idx % 2 and 0 <= int(f['screened']) < int(f['trials'])
        assert float(f['max_objective_diff']) == float(f['max_score_diff']) == int(f['decision_changes']) == 0
        a, b, d = (float(f[k]) for k in ('fit_cpu', 'fast_fit_cpu', 'design_cpu'))
        assert min(a, b, d) > 0
        close(f['fit_ratio'], a/b)
        close(f['including_design_ratio'], (a+d)/(b+d))
        assert z['format'] == 'TT' and z['pair1_first'] == ('stream', 'tiled')[idx % 2]
        assert int(z['n_test']) == int(r['n_test'])
        assert int(z['decision_changes']) == int(z['strict_changes']) == 0
        assert max(float(z[k]) for k in ('strict_diff', 'max_score_diff')) < 1e-10
        for arm in ('stream', 'tiled'):
            close(z[arm+'_cpu_s'], median(z, arm+'_pair{}', 6))
        close(z['speedup'], float(z['stream_cpu_s'])/float(z['tiled_cpu_s']))
        for gain in (f['gain'], z['gain'], r['v4_gain']):
            close(gain, old[key]['gain'])
        close(r['v5_gain'], new[key]['gain'])
        assert r['fit_first'] == r['pair1_first'] == ('v4', 'v5')[(idx + int(reverse)) % 2]
        assert all(int(r[k]) == 1 for k in r if k.endswith('_mex'))
        assert float(r['v5_max_score_diff']) < 1e-10 and int(r['v5_decision_changes']) == 0
        for metric in BASE:
            close(r[metric], new[key][metric])
        for v in ('v4', 'v5'):
            close(r[v+'_predict_cpu_s'], median(r, v+'_pair{}_s', 4))
            assert float(r[v+'_fit_cpu_s']) > 0 and int(r[v+'_bytes']) > 0
        for step in ('fit', 'predict'):
            close(r[step+'_speedup'], float(r['v4_'+step+'_cpu_s'])/float(r['v5_'+step+'_cpu_s']))
    for rows, name in [(fits, 'fit_ratio'), (fits, 'including_design_ratio'), (frozen, 'speedup'),
                       (total, 'fit_speedup'), (total, 'predict_speedup')]:
        vals = np.array([float(rows[n, s][name]) for n, s in product(TASKS, SPLITS)])
        print(name, np.median(vals), 'faster', sum(vals > 1), 'by task', np.median(vals.reshape(5, 5), 1))
    for step in ('fit_cpu_s', 'predict_cpu_s', 'bytes'):
        print(step, [sum(float(r[v+'_'+step]) for r in total.values()) for v in ('v4', 'v5')])


def check_structure(current):
    """Check that replacing response transfer did not change TT training."""
    structure(current, 'press_structure')
    for penalty in ('exclusive', 'ridge'):
        old, new = [paired([r for r in table(name) if r['penalty'] == penalty])
                    for name in ('response_structure', 'press_structure')]
        for key, r in new.items():
            for column in ('lambda1', 'lambda2', 'initial_objective', 'final_objective'):
                close(r[column], old[key][column])
            for column in ('sweeps', 'rows', 'active_rows', 'a_size', 'b_size', 'c_size',
                           'a_nnz', 'b_nnz', 'c_nnz'):
                assert int(r[column]) == int(old[key][column])
            if penalty == 'exclusive':
                close(r['initial_objective'], current[key]['initial'])
                close(r['final_objective'], current[key]['final'])


def sparse(file, ref):
    full = paired([r for r in table('response_structure') if r['penalty'] == 'exclusive'])
    rows = paired(table(file))
    for key, r in rows.items():
        base = full[key]
        for q in BASE+['gain']:
            close(r[q], ref[key][q])
        close(r['objective'], base['final_objective'])
        assert 0 <= float(r['new_objective']) <= float(r['objective'])
        assert int(r['active_before']) == int(r['active_after']) <= int(r['n_train'])
        assert int(r['b_size']) == int(r['rank'])*int(r['n_train'])
        for field in ('size', 'nnz'):
            assert int(r['full_'+field]) == sum(int(base[t+'_'+field]) for t in 'abc')
        removed = int(r['b_nnz'])-int(r['b_sparse_nnz'])
        assert 0 <= removed == int(r['full_nnz'])-int(r['full_sparse_nnz'])
        assert int(r['active_after']) <= int(r['b_sparse_nnz']) <= int(r['b_nnz']) <= int(r['b_size'])
        assert max(float(r[k]) for k in ('map_error', 'moment_error')) <= 1e-10
        assert all(float(r[k]) == 0 for k in ('test_max_diff', 'test_flips', 'val_max_diff', 'val_flips'))
    def values(k):
        return np.array([float(r[k]) for r in rows.values()])
    for block in ('b_', 'full_'):
        print(file, block, 'zeros', [1-values(block+k).sum()/values(block+'size').sum()
                                      for k in ('nnz', 'sparse_nnz')])
    print('Objective decrease', sum(values('new_objective') < values('objective')),
          np.median(1-values('new_objective')/values('objective')),
          'median extra CPU fraction', np.median(values('sparse_cpu_s')/values('fit_cpu_s')))


def additional(external=False):
    if external:
        sizes = {'emodb535': 535, 'yahoo8': 8157}
        models = ('press', 'response', 'off')
        rows = table('press_external')
        repeats = (1,)
    else:
        sizes = {'emotions': 593, 'plant': 978, 'scene': 2407}
        models = ('press', 'response', 'off', 'uncorrected')
        rows = table('press_folds')
        repeats = (1, 2)
    keys = list(product(sizes, repeats, SPLITS, FORMATS, models))
    lookup = {(r['dataset'], int(r.get('repeat', 1)), int(r['fold']), r['format'], r['model']): r
              for r in rows}
    assert len(rows) == len(keys) and set(lookup) == set(keys)
    for n, rep, fmt, model in product(sizes, repeats, FORMATS, models):
        counts = np.zeros(3, dtype=int)
        for k in SPLITS:
            r = lookup[n, rep, k, fmt, model]
            if not external:
                assert int(r['seed']) == 912300+rep
            assert all(0 <= float(r[q]) <= 1 for q in BASE)
            assert 0 <= float(r['gain']) <= (0 if model == 'off' else 16)
            use = [int(r[q]) for q in ('n_train', 'n_validation', 'n_test')]
            assert min(use) > 0 and sum(use) == sizes[n]
            counts += use
        np.testing.assert_array_equal(counts, np.array([3, 1, 1])*sizes[n])
    for model in models[1:]:
        gaps = np.array([[float(lookup[n, rep, k, fmt, 'press'][q])-float(lookup[n, rep, k, fmt, model][q])
                          for q in BASE] for n, rep, k, fmt in product(sizes, repeats, SPLITS, FORMATS)])
        gaps = gaps.reshape(len(sizes), len(repeats), 5, 3, 4)
        print('External' if external else 'Rotations', 'vs', model, describe(gaps.mean(axis=(1, 2)).ravel()),
              'by dataset', gaps.mean(axis=(1, 2, 3, 4)), 'by repeat', gaps.mean(axis=(0, 2, 3, 4)))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions')
    old = paired([r for r in table('response_fits') if r['arm'] == 'TT' and r['protocol'] == 'response'])
    new = paired([r for r in table('press_fits') if r['format'] == 'TT'
                  and r['protocol'] == r['model'] == 'press'])
    times(old, new)
    print('Reversed order')
    times(old, new, True)
    check_structure(new)
    sparse('sparse5', old)
    sparse('sparse5_press', new)
    additional()
    additional(True)
    print('PASS V5 timing, sparsity and supplementary comparisons')
