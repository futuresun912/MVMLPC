"""Audit joint fitting against separate V6 fits. Count each CPU pair once."""
from itertools import product

import numpy as np

from press_report import FORMATS, RESULTS, TASKS, read


def check():
    if not __debug__:
        raise SystemExit('Enable assertions')
    rows = read(RESULTS/'formats6.csv')
    ref = {(r['dataset'], r['format']): r for r in read(RESULTS/'shrink_direct.csv')
           if r['protocol'] == 'press' and int(r['split']) == 1}
    sizes = {r['dataset']: r for r in read(RESULTS/'press_cpu.csv') if int(r['split']) == 1}
    pairs = {(r['dataset'], r['format']): r for r in rows}
    assert set(pairs) == set(ref) == set(product(TASKS, FORMATS))
    assert len(rows) == len(pairs) == 15
    seconds = []
    for i, name in enumerate(TASKS):
        times = []
        for fmt in FORMATS:
            r, base = pairs[name, fmt], ref[name, fmt]
            assert int(r['split']) == 1 and int(r['joint_first']) == i % 2
            for k in ('n_train', 'n_validation', 'n_test'):
                assert int(r[k]) == int(sizes[name][k])
            assert all(int(r[k]) == 1 for k in ('history_equal', 'rule_equal', 'factors_equal'))
            assert float(r['max_score_diff']) == int(r['decision_changes']) == 0
            np.testing.assert_allclose([float(r['gain']), float(r['objective'])],
                                       [float(base['gain']), float(base['final'])],
                                       rtol=1e-10, atol=1e-10)
            t = [float(r[k]) for k in ('separate_cpu_s', 'joint_cpu_s')]
            assert all(np.isfinite(x) and x > 0 for x in t)
            np.testing.assert_allclose(t[0]/t[1], float(r['speedup']), rtol=1e-10, atol=0)
            times.append(t)
        # Three formats share a single pair of timings.
        assert times[0] == times[1] == times[2]
        seconds.append(times[0])
        print(name, 'separate, joint', times[0], 'speedup', times[0][0]/times[0][1])
    separate, joint = np.array(seconds).T
    print('Median speedup', np.median(separate/joint), 'wins', int(sum(separate > joint)),
          'CPU seconds', separate.sum(), joint.sum(), 'total speedup', separate.sum()/joint.sum())
    print('PASS 5 joint training pairs and 15 matching format records')


if __name__ == '__main__':
    check()
