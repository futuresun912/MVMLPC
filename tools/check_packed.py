"""Check reported paired timings, masks and rare-label sensitivity offline."""
from itertools import product
import numpy as np

from audit import BASE, ROOT, read
from transfer_report import TASKS

RESULTS = ROOT / 'results'
KEYS = set(product(TASKS, range(1, 6)))


def paired(rows):
    by = {(r['dataset'], int(r['split'])): r for r in rows}
    assert set(by) == KEYS and len(rows) == len(KEYS)
    return by


def check_masks(file, base):
    data = paired(read(RESULTS/file))
    before = after = flips = 0
    deltas = []
    for key, r in data.items():
        a, b = int(r['nnz']), int(r['pruned_nnz'])
        assert 0 < b <= a <= int(r['parameters'])
        before += a
        after += b
        flips += int(r['test_flips'])
        assert float(r['val_max_drift']) <= .001 and float(r['val_mse_delta']) <= 1e-6
        for q in ('auc', 'auc_label'):
            assert float(r['val_pruned_'+q])+1.1e-12 >= float(r['val_'+q])
        for q in BASE+['auc_label', 'gain']:
            np.testing.assert_allclose(float(r[q]), float(base[key][q]), rtol=1e-11, atol=1e-12)
        for q in BASE:
            delta = float(r['pruned_'+q])-float(r[q])
            if not int(r['test_flips']) and q != 'auc':
                assert abs(delta) < 1e-12
            deltas.append(delta)
    print(file, before, '->', after, 'removed', 1-after/before,
          'test flips', flips, 'main metric losses', sum(x < -1e-12 for x in deltas))


def check_timing():
    cpu = paired(read(RESULTS/'adaptive_cpu.csv'))
    for r in cpu.values():
        assert int(r['v3_decision_changes']) == 0 and float(r['v3_max_score_diff']) < 1e-10
        for v in ('v2', 'v3'):
            pred = [float(r[f'{v}_pair{i}_s']) for i in range(1, 5)]
            assert min(pred) > 0
            np.testing.assert_allclose(np.median(pred), float(r[v+'_predict_cpu_s']))
        for step in ('fit', 'predict'):
            ratio = float(r['v2_'+step+'_cpu_s'])/float(r['v3_'+step+'_cpu_s'])
            np.testing.assert_allclose(ratio, float(r[step+'_speedup']))
    same = read(RESULTS/'predict_fast.csv')
    assert len(same) == 60
    assert {(r['dataset'], r['transfer'], int(r['pair'])) for r in same} == set(
        product(TASKS, ('ridge', 'weber'), range(1, 7)))
    for r in same:
        assert float(r['max_score_diff']) < 1e-10 and int(r['decision_changes']) == 0
        assert int(r['fast_chain_bytes']) <= int(r['apply_chain_bytes'])
        np.testing.assert_allclose(float(r['ratio']), float(r['apply_cpu_s'])/float(r['fast_cpu_s']))
    for step in ('fit', 'predict'):
        print('V2/V3 median', step, np.median([float(r[step+'_speedup']) for r in cpu.values()]))


def check_rare():
    rows = read(RESULTS/'rare_holdouts.csv')
    data = {(int(r['repeat']), int(r['fold']), r['format'], r['model']): r for r in rows}
    assert len(data) == len(rows) == 90
    delta = []
    for key in product([1, 2], range(1, 6), ['TT', 'TR', 'CP']):
        v2, new, off = [data[key+(a,)] for a in ('v2', 'v3', 'v3_no_tail')]
        for r in (v2, new, off):
            assert int(r['seed']) == 912100+key[0]
            assert sum(int(r[k]) for k in ('n_train', 'n_validation', 'n_test')) == 978
        assert new['gain'] == off['gain'] and new['auc'] == off['auc']
        delta.append([float(new[q])-float(off[q]) for q in BASE])
    print('Plant mean changes from the extra rule', dict(zip(BASE, np.mean(delta, axis=0))))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable assertions to run the audit')
    for file, source, budget in [('pruning_adaptive.csv', 'adaptive_fits.csv', 'adaptive'),
                                 ('pruning_v3.csv', 'code_fits.csv', 'balanced')]:
        base = paired([r for r in read(RESULTS/source) if r['arm'] == 'TT' and r['protocol'] == budget])
        check_masks(file, base)
    check_timing()
    check_rare()
    print('PASS packaged experiment checks')
