"""Rebuild V6 from held-out score components and check fresh solver fits."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from adaptive_report import decide, describe, pooled
from audit import BASE, ROOT, labels, metric, read, write
from press_report import ARMS, BUDGETS, CONTROLS, FORMATS, RESULTS, SPLITS, TASKS, key_by
from transfer_report import verify

MODELS = ('press',) + CONTROLS


def calibrate(train, truth, val):
    """Reproduce the F1 search with complete tie groups on validation data."""
    rule = pooled(train, truth, val)
    n = len(truth)
    for col in range(val.shape[1]):
        raw, y = val[:, col], truth[:, col]
        pos = int(y.sum())
        if pos in (0, n) or np.ptp(raw) == 0:
            continue
        order = np.argsort(-raw, kind='stable')
        ends = np.flatnonzero(np.r_[np.diff(raw[order]) != 0, True])
        f1 = 2*np.cumsum(y[order])[ends]/(ends+1+pos)
        chosen = raw[order[ends[f1.argmax()]]]
        target = (chosen-rule['offset'][col])/rule['scale'][col]
        old = rule['threshold'][col]
        rule['threshold'][col] = old + (.5*n/(n+256))*(target-old)
    return rule


def replay(name, split, press, response, calibration=calibrate):
    y, order = labels(name, split)
    y = np.asarray(y, dtype=float)
    i, j, t = np.split(order-1, [int(.6*len(y)+.5), int(.8*len(y)+.5)])
    saved = []
    for path, version in ((press, 5), (response, 4)):
        data = loadmat(path/f'{name}_{split}.mat', simplify_cells=True)
        assert (data['name'], data['split'], data['version']) == (name, split, version)
        for idx, key in zip((i, j, t), 'IJT'):
            np.testing.assert_array_equal(data[key]-1, idx)
        saved.append(data['rows'])
    joint, controls = saved
    for fmt, arm in product(FORMATS, MODELS):
        if arm in ARMS:
            g = joint[fmt]
            local = g[arm]
            lv = local['lv']
            energy = np.square(lv).sum()
            gain = np.clip(((y[j]-g['gv'])*lv).sum()/energy, 0, 16) if energy else 0.
            np.testing.assert_allclose(gain, local['gain'], rtol=2e-11, atol=1e-12)
        else:
            g = controls['global'+fmt if arm == 'global' else 'warm']
            local = {}
            lv = 0.
            if arm == 'global':
                assert not any(np.any(g[k]) for k in ('lv', 'l', 'l80'))
            gain = 0.
        rule = calibration(y[i], y[j], g['gv']+gain*lv)
        for budget, suffix in zip(BUDGETS, ('', '80')):
            s = g['g'+suffix]+gain*local.get('l'+suffix, 0.)
            values = metric(y[t], s, decide(s, rule))
            yield dict(protocol=budget, dataset=name, split=split, format=fmt, model=arm,
                       **{q: values[q] for q in BASE})


def parse(rows):
    return [dict(r, split=int(r['split']), **{q: float(r[q]) for q in BASE}) for r in rows]


def verify_direct(table, current, old):
    inputs = key_by(table, ('protocol', 'dataset', 'split', 'format'))
    assert len(inputs) == 150
    for budget, name, split, fmt in product(BUDGETS, TASKS, SPLITS, FORMATS):
        row = inputs[budget, name, str(split), fmt]
        ref = old[budget, name, str(split), fmt, 'press']
        for k in ('gain', 'initial', 'final'):
            np.testing.assert_allclose(float(row[k]), float(ref[k]), rtol=1e-9, atol=1e-10)
        assert 0 <= float(row['max_score_diff']) < 1e-9 and int(row['decision_changes']) == 0
        assert min(float(row[k]) for k in ('design_cpu_s', 'fit_cpu_s')) > 0
        for q in BASE:
            v = current[budget, name, split, fmt, 'press'][q]
            np.testing.assert_allclose(float(row[q]), v, rtol=0, atol=1e-11)
    print('PASS 150 independently trained models, maximum frozen score drift',
          max(float(x['max_score_diff']) for x in table))


def compare(rows, folder, direct=True):
    fits = key_by(rows, ('protocol', 'dataset', 'split', 'format', 'model'))
    before = key_by(read(folder/'press_fits.csv'), ('protocol', 'dataset', 'split', 'format', 'model'))
    previous = key_by(read(folder/'press_comparison.csv'), ('protocol', 'dataset', 'format', 'metric'))
    paper = {(r['dataset'], r['variant'], r['metric']): float(r['mean'])
             for r in read(ROOT/'reference/kais_targets.csv') if r['table'] == '6'}
    assert len(fits) == 1050
    if direct:
        verify_direct(read(folder/'shrink_direct.csv'), fits, before)
    comp, effects = [], []
    for budget, name, fmt, q in product(BUDGETS, TASKS, FORMATS, BASE):
        def scores(arm):
            return np.array([fits[budget, name, s, fmt, arm][q] for s in SPLITS])
        base = np.array([float(before[budget, name, str(s), fmt, 'press'][q]) for s in SPLITS])
        values = {a: scores(a) for a in MODELS}
        assert all(np.all((x >= 0) & (x <= 1)) for x in values.values())
        current = values.pop('press')
        if q == 'auc':
            np.testing.assert_allclose(current, base, rtol=0, atol=1e-12)
            for arm in CONTROLS:
                ref = previous[budget, name, fmt, q]
                np.testing.assert_allclose(values[arm].mean(), float(ref[arm]), rtol=0, atol=1e-12)
        target = paper[name, fmt, q]
        key = dict(protocol=budget, dataset=name, format=fmt, metric=q)
        comp.append(dict(**key, paper=target, observed=current.mean(), sd=current.std(ddof=1),
                         met=int(current.mean() >= target), delta_paper=current.mean()-target,
                         v5=base.mean(), delta_v5=current.mean()-base.mean(),
                         **{k: a.mean() for k, a in values.items()}))
        for arm, control in dict(v5=base, **values).items():
            gap = current-control
            effects.append(dict(**key, control=arm, delta=gap.mean(), paired_sd=gap.std(ddof=1),
                                wins=int(sum(gap > 1e-12)), ties=int(sum(abs(gap) <= 1e-12)),
                                losses=int(sum(gap < -1e-12))))
    for budget in BUDGETS:
        group = [r for r in comp if r['protocol'] == budget]
        worst = min(group, key=lambda r: r['delta_paper'])
        print(budget, 'met', sum(r['met'] for r in group), 'of', len(group), 'minimum margin',
              worst['dataset'], worst['format'], worst['metric'], worst['delta_paper'])
        for arm in ('v5',)+CONTROLS:
            print('vs', arm, describe([r['observed']-r[arm] for r in group]))
        for field, keys in [('metric', BASE), ('dataset', TASKS)]:
            for key in keys:
                print(key, describe([r['delta_v5'] for r in group if r[field] == key]))
    return comp, effects


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--press', type=Path)
    ap.add_argument('--response', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--results', type=Path, default=RESULTS)
    args = ap.parse_args()
    raw = (args.press, args.response, args.output)
    if not __debug__ or (any(raw) and not all(raw)):
        ap.error('Enable assertions. Raw replay needs --press, --response and --output together.')
    if args.press:
        fits = [r for name, split in product(TASKS, SPLITS)
                for r in replay(name, split, args.press, args.response)]
    else:
        fits = parse(read(args.results/'shrink_fits.csv'))
    comp, effects = compare(fits, args.results)
    for name, data in [('fits', fits), ('comparison', comp), ('effects', effects)]:
        path = 'shrink_'+name+'.csv'
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            write(args.output/path, data)
        else:
            verify(data, read(args.results/path))
    print('PASS 1050 held-out records, 120 means and 840 paired comparisons')


if __name__ == '__main__':
    main()
