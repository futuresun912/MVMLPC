"""Verify paired first-split CPU measurements and V5 sweep equivalence."""
from itertools import product

import numpy as np

from press_report import FORMATS, RESULTS, TASKS, read


def check():
    if not __debug__:
        raise SystemExit('Enable assertions')
    rows = read(RESULTS/'fit6.csv')
    base = {(r['dataset'], r['format']): r for r in read(RESULTS/'press_fits.csv')
            if r['model'] == r['protocol'] == 'press' and int(r['split']) == 1}
    previous = {r['dataset']: r for r in read(RESULTS/'fit5.csv') if int(r['split']) == 1}
    keys = [(r['dataset'], r['format']) for r in rows]
    assert len(rows) == len(base) and set(keys) == set(base) == set(product(TASKS, FORMATS))
    views = dict(zip(('emotions', 'plant', 'scene', 'pascal07', 'mirflickr'), (2, 3, 2, 6, 6)))
    seconds, ratios = [], []
    for (name, fmt), r in zip(keys, rows):
        assert int(r['split']) == 1 and int(r['native']) == 1
        assert int(r['v6_first']) == (fmt == 'TR')
        assert float(r['objective_diff']) == float(r['score_diff']) == int(r['flips']) == 0
        assert 0 <= int(r['v5_screened']) <= int(r['v6_screened']) < int(r['trials'])
        v = views[name]
        assert int(r['reused']) % v == 0
        assert 0 <= int(r['reused'])//v <= (1 if v == 6 else 3)
        if fmt == 'TT':
            assert int(r['trials']) == int(previous[name]['trials'])
            assert int(r['v5_screened']) == int(previous[name]['screened'])
        np.testing.assert_allclose(float(r['gain']), float(base[name, fmt]['gain']),
                                   rtol=1e-10, atol=1e-10)
        t = np.array([[float(r[f'fit{a}_s{i}']) for i in (1, 2)] for a in (5, 6)])
        assert np.isfinite(t).all() and np.all(t > 0)
        seconds.append(t.sum(axis=1))
        ratio = seconds[-1][0]/seconds[-1][1]
        np.testing.assert_allclose(ratio, float(r['speedup']), rtol=1e-10, atol=0)
        ratios.append(ratio)
    for group in ('all', *FORMATS):
        mask = np.array([group in ('all', fmt) for _, fmt in keys])
        vals = np.array(ratios)[mask]
        old, new = np.array(seconds)[mask].sum(axis=0)
        print(group, 'median', np.median(vals), 'wins', sum(vals > 1), 'of', len(vals),
              'CPU seconds', old, new, 'ratio of totals', old/new)
    for k in ('trials', 'v5_screened', 'v6_screened', 'reused'):
        print(k, sum(int(r[k]) for r in rows))
    print('PASS 15 paired V5 and V6 training comparisons')


if __name__ == '__main__':
    check()
