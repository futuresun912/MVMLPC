"""Check PRESS transfer, calibration, matched controls and Table 6 means."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from adaptive_report import FORMATS, RESPONSE, decide, describe, pooled
from audit import BASE, ROOT, labels, metric, read, write
from transfer_report import TASKS, verify

BUDGETS = ('press', 'refit_press')
ARMS = ('press', 'uncorrected', 'pooled', 'response', 'off')
CONTROLS = ARMS[1:] + ('global', 'warm')
RESULTS = ROOT / 'results'
SPLITS = range(1, 6)


def replay(raw, name, split):
    f = loadmat(raw/f'{name}_{split}.mat', simplify_cells=True)
    assert (f['name'], f['split'], f['version']) == (name, split, 5)
    assert set(f['rows']) == set(FORMATS)
    o = f['o']
    assert o['pressCodes'] and o['responseCodes'] and o['adaptive'] and o['fastDesign']
    assert o['transfer'] == 'ridge' and o['tailCoverage'] == .5 and o['codeRidge'] == .1
    assert o['seed'] == 41100+split and o['penalty'] == 'exclusive'
    assert o['maxIter'] == (2 if o['mode'] == 'image' else 4)
    if o['mode'] == 'image':
        assert o['rank'] == 12 and o['standardizeRank']
    np.testing.assert_array_equal(o['gains'], [0, 16])
    np.testing.assert_array_equal(o['ridge'], 2.**np.arange(-4, 5))
    y, order = labels(name, split)
    y = y.astype(float)
    i, j, t = np.split(order-1, [int(.6*len(y)+.5), int(.8*len(y)+.5)])
    for key, idx in zip('IJT', (i, j, t)):
        np.testing.assert_array_equal(f[key]-1, idx)
    for fmt in FORMATS:
        r = f['rows'][fmt]
        for arm in ARMS:
            z = r[arm]
            lv = z['lv']
            if arm == 'off':
                assert not any(np.any(z[k]) for k in ('lv', 'l', 'l80'))
            energy = np.square(lv).sum()
            gain = np.clip(((y[j]-r['gv'])*lv).sum()/energy, 0, 16) if energy else 0.
            np.testing.assert_allclose(gain, z['gain'], rtol=2e-11, atol=1e-12)
            rule = pooled(y[i], y[j], r['gv']+gain*lv)
            assert rule.keys() == z['rule'].keys()
            for field, value in rule.items():
                np.testing.assert_allclose(value, z['rule'][field], rtol=2e-11, atol=2e-12)
            for phase, (budget, suffix) in enumerate(zip(BUDGETS, ('', '80'))):
                s = r['g'+suffix]+gain*z['l'+suffix]
                h = decide(s, rule)
                np.testing.assert_array_equal(h, z['H'+suffix])
                obj = np.atleast_1d(r['objective'+suffix])
                assert np.isfinite(obj).all() and np.all(np.diff(obj) <= 1e-8)
                mean, peak, clipped = f['stats'][phase]
                yield dict(protocol=budget, dataset=name, split=split, format=fmt, model=arm,
                           gain=gain, mean_leverage=mean, max_leverage=peak, clipped=int(clipped),
                           initial=obj[0], final=obj[-1], **metric(y[t], s, h))


def key_by(rows, columns):
    data = {tuple(r[k] for k in columns): r for r in rows}
    assert len(data) == len(rows)
    return data


def check(rows, folder):
    assert len(rows) == 750
    data = key_by(rows, ('protocol', 'dataset', 'split', 'format', 'model'))
    ref = key_by(read(folder/'response_fits.csv'), ('protocol', 'dataset', 'split', 'arm'))
    lookup = {}
    for p, old in zip(BUDGETS, RESPONSE):
        for n, s, a in product(TASKS, SPLITS, FORMATS):
            base = data[p, n, s, a, 'press']
            for arm in ARMS:
                row = data[p, n, s, a, arm]
                assert 0 <= row['gain'] <= 16
                assert row['gain'] == data[BUDGETS[0], n, s, a, arm]['gain']
                assert 0 <= row['mean_leverage'] <= row['max_leverage'] <= 1
                assert row['clipped'] >= 0 and (row['clipped'] > 0) == (row['max_leverage'] > .99)
                assert 0 <= row['final'] <= row['initial']
                assert all(row[k] == base[k] for k in ('initial', 'final', 'mean_leverage', 'max_leverage', 'clipped'))
                assert all(0 <= row[q] <= 1 for q in BASE)
                if not row['gain']:
                    for q in BASE:
                        assert abs(row[q]-data[p, n, s, a, 'off'][q]) < 1e-12
                lookup[p, n, s, a, arm] = row
            for arm, target in [('response', a), ('off', 'noLocal'+a), ('global', 'global'+a), ('warm', 'warm')]:
                v4 = ref[old, n, str(s), target]
                if arm in ARMS:
                    for q in BASE+['gain', 'score_mse']:
                        np.testing.assert_allclose(lookup[p, n, s, a, arm][q], float(v4[q]),
                                                   atol=1e-10, rtol=1e-10)
                else:
                    lookup[p, n, s, a, arm] = {q: float(v4[q]) for q in BASE}
    return lookup


def compare(lookup):
    paper = {(r['dataset'], r['variant'], r['metric']): float(r['mean'])
             for r in read(ROOT/'reference/kais_targets.csv') if r['table'] == '6'}
    comparisons, effects = [], []
    for p, n, a, q in product(BUDGETS, TASKS, FORMATS, BASE):
        def scores(arm):
            return np.array([lookup[p, n, s, a, arm][q] for s in SPLITS])
        x = scores('press')
        y = paper[n, a, q]
        means = {c: scores(c).mean() for c in CONTROLS}
        info = dict(protocol=p, dataset=n, format=a, metric=q)
        comparisons.append(dict(**info, paper=y, observed=x.mean(), sd=x.std(ddof=1),
                                met=int(x.mean() >= y), delta_paper=x.mean()-y,
                                delta_v4=x.mean()-means['response'], **means))
        for ctrl in CONTROLS:
            gap = x-scores(ctrl)
            effects.append(dict(**info, control=ctrl, delta=gap.mean(), paired_sd=gap.std(ddof=1),
                                wins=int(sum(gap > 1e-12)), ties=int(sum(abs(gap) <= 1e-12)),
                                losses=int(sum(gap < -1e-12))))
    return comparisons, effects


def parse(rows):
    text_fields = ('protocol', 'dataset', 'format', 'model')
    return [{k: v if k in text_fields else int(v) if k in ('split', 'clipped') else float(v)
             for k, v in r.items()} for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path)
    ap.add_argument('--results', type=Path, default=RESULTS)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if not __debug__ or (args.raw and not args.output):
        ap.error('Enable assertions and supply --output with --raw')
    if args.raw:
        rows = [r for n, s in product(TASKS, SPLITS) for r in replay(args.raw, n, s)]
    else:
        rows = parse(read(args.results/'press_fits.csv'))
    comp, effects = compare(check(rows, args.results))
    assert len(comp) == 120 and len(effects) == 720
    for name, values in [('fits', rows), ('comparison', comp), ('effects', effects)]:
        file = 'press_'+name+'.csv'
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            write(args.output/file, values)
        else:
            verify(values, read(args.results/file))
    for p in BUDGETS:
        cells = [r for r in comp if r['protocol'] == p]
        worst = min(cells, key=lambda r: r['delta_paper'])
        print(p, 'met', sum(r['met'] for r in cells), 'of', len(cells),
              'smallest margin', worst['dataset'], worst['format'], worst['metric'], worst['delta_paper'])
        for c in CONTROLS:
            print('  vs', c, describe([r['observed']-r[c] for r in cells]))
        for n in TASKS:
            print(' ', n, 'vs V4', describe([r['delta_v4'] for r in cells if r['dataset'] == n]))
    print('PASS 750 rows, 120 mean comparisons and 720 paired effects')


if __name__ == '__main__':
    main()
