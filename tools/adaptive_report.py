"""Audit adaptive calibration from raw score components or published CSVs."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from audit import ROOT, BASE, AUX, classify, compare, labels, metric, read, write
from transfer_report import TASKS, PROTOCOLS, verify

FORMATS = ('TT', 'TR', 'CP')
GLOBAL = tuple('global'+a for a in FORMATS)
DISABLED = tuple('noLocal'+a for a in FORMATS)
FROZEN = tuple('frozen'+a for a in FORMATS)
LINEAR = tuple('linear'+a for a in FORMATS)
ARMS = FORMATS + GLOBAL + DISABLED + FROZEN + ('warm',)
BUDGETS = ('adaptive', 'refit_adaptive')
RESPONSE = ('response', 'refit_response')


def pooled(y, v, scores):
    """Rebuild all 448 validation margins using threshold histograms."""
    mean = y.mean(0)
    freq = (mean + .01) / (mean + .01).mean()
    force = y.any(1).all()
    grid = np.r_[.01, .02, .035, np.arange(2, 21)/40, .55, .60, .65, .75, 1., 2.]
    n, d = v.shape
    row = v.sum(1)[:, None]
    col = v.sum(0)[:, None]
    codes = np.arange(n)
    k = len(grid) + 1
    byrow = codes[:, None] * k
    bycol = np.arange(d)[None, :] * k
    hit = v.astype(bool)

    def counts(index, size):
        bins = np.bincount(index.ravel(), minlength=size*k).reshape(size, k)
        return np.cumsum(bins[:, :0:-1], axis=1)[:, ::-1]

    utility, slopes, biases = [], [], []
    for rho in (0, .3, .6, .85):
        for power in (0, .2, .4, .6):
            scale = freq**power
            x = (scores-rho*mean)/scale
            bins = np.searchsorted(grid, x, side='right')
            if force:
                bins[codes, x.argmax(1)] = k-1
            ir, ic = bins+byrow, bins+bycol
            pr, tr = counts(ir, n), counts(ir[hit], n)
            pc, tc = counts(ic, d), counts(ic[hit], d)
            acc = (tr/np.maximum(1, row+pr-tr)).mean(0)
            macro = (2*tc/np.maximum(1, col+pc)).mean(0)
            micro = 2*tc.sum(0)/np.maximum(1, col.sum()+pc.sum(0))
            utility.append((acc+3*macro+micro)/5)
            slopes.append(1/scale)
            biases.append(rho*mean/scale)
    u = np.asarray(utility)
    w = np.exp((u-u.max()) * (10*np.sqrt(n)))
    w /= w.sum()
    scale = 1/(w.sum(1) @ slopes)
    rule = dict(scale=scale, offset=(w.sum(1) @ biases)*scale,
                threshold=np.full(d, w.sum(0) @ grid), atleastone=force)
    tail = np.full(d, np.inf)
    for c, x in enumerate(n*mean):
        k = int(np.floor(.5*x+.5))
        if x < 12 and 0 < k < n:
            z = np.sort((scores[:, c]-rule['offset'][c])/scale[c])[::-1]
            if z[k-1] > z[k] and z[k-1] < rule['threshold'][c]:
                tail[c] = z[k-1]
    if np.isfinite(tail).any():
        rule['tail'] = tail
    return rule


def decide(s, rule):
    z = (s-rule['offset'])/rule['scale']
    return classify(z, rule) | (z >= rule.get('tail', np.inf))


def score_files(raw, response=False):
    budgets = RESPONSE if response else BUDGETS
    arms = ARMS+LINEAR if response else ARMS
    for name in TASKS:
        for split in range(1, 6):
            f = loadmat(raw/f'{name}_{split}.mat', simplify_cells=True)
            assert (f['name'], f['split'], f['version']) == (name, split, 4 if response else 3.3)
            o = f['o']
            assert o['adaptive'] and o['transfer'] == 'ridge' and o['tailCoverage'] == .5
            np.testing.assert_array_equal(o['gains'], [0, 16])
            assert o['maxIter'] == (2 if o['mode'] == 'image' else 4)
            if response:
                assert o['responseCodes'] and o['fastDesign']
                if o['mode'] == 'image':
                    assert o['rank'] == 12
            y, order = labels(name, split)
            y = y.astype(float)
            i, j, t = np.split(order-1, [int(.6*len(y)+.5), int(.8*len(y)+.5)])
            for key, idx in zip('IJT', (i, j, t)):
                np.testing.assert_array_equal(f[key]-1, idx)
            rows = f['rows']
            assert set(rows) == set(ARMS)-set(FROZEN)
            if response:
                for fmt in FORMATS:
                    z = rows[fmt]
                    rows['linear'+fmt] = dict(
                        gv=z['gv'], g=z['g'], g80=z['g80'], lv=z['linearV'],
                        l=z['linear'], l80=z['linear80'], gain=z['linearGain'],
                        rule=z['linearRule'])
            for arm in arms:
                key = arm[-2:] if arm in DISABLED+FROZEN else arm
                z = rows[key]
                lv = z.get('lv', np.zeros_like(z['gv']))
                energy = np.square(lv).sum()
                gain = 0.
                if arm in FORMATS+LINEAR and energy > 0:
                    gain = np.clip(((y[j]-z['gv'])*lv).sum()/energy, 0, 16)
                if arm in GLOBAL:
                    assert not any(np.any(z[k]) for k in ('lv', 'l', 'l80'))
                    gain = 1.
                if arm not in FROZEN:
                    np.testing.assert_allclose(gain, rows[arm]['gain'], rtol=2e-11, atol=1e-12)
                    val = z['gv']+gain*lv
                    rule = pooled(y[i], y[j], val)
                    assert rule.keys() == rows[arm]['rule'].keys()
                    for field, value in rule.items():
                        np.testing.assert_allclose(value, rows[arm]['rule'][field],
                                                   rtol=2e-11, atol=2e-12)
                    if arm in FORMATS+GLOBAL:
                        compare(metric(y[j], val, decide(val, rule)), z['validation'])
                else:
                    rule = rows[key]['rule']
                for budget, suffix in zip(budgets, ('', '80')):
                    s = z['g'+suffix] + gain*z.get('l'+suffix, 0.)
                    h = decide(s, rule)
                    if arm in FORMATS+GLOBAL:
                        np.testing.assert_array_equal(h, z['H'+suffix])
                        obj = np.atleast_1d(z['objective'+suffix])
                        assert np.isfinite(obj).all() and np.all(np.diff(obj) <= 1e-8)
                    stats = metric(y[t], s, h)
                    base = stats if 'tail' not in rule else metric(
                        y[t], s, classify((s-rule['offset'])/rule['scale'], rule))
                    yield dict(protocol=budget, dataset=name, split=split, arm=arm,
                               gain=gain, **stats, **{'pooled_'+q: base[q] for q in BASE})


def summarize(rows, response=False):
    budgets = RESPONSE if response else BUDGETS
    arms = ARMS+LINEAR if response else ARMS
    groups = defaultdict(list)
    for r in rows:
        groups[r['protocol'], r['dataset'], r['arm']].append(r)
    assert len(groups) == len(budgets)*len(TASKS)*len(arms)
    for p in budgets:
        for n in TASKS:
            for a in arms:
                group = groups[p, n, a]
                assert sorted(int(r['split']) for r in group) == list(range(1, 6))
                out = dict(protocol=p, dataset=n, arm=a, splits=5)
                for q in BASE + AUX + ['gain']:
                    x = np.array([float(r[q]) for r in group])
                    assert np.isfinite(x).all()
                    if q == 'gain':
                        assert np.all((x >= 0) & (x <= 16))
                        if a not in FORMATS+LINEAR:
                            assert np.all(x == int(a in GLOBAL))
                    elif q != 'score_mse':
                        assert np.all((x >= 0) & (x <= 1))
                    out[q], out[q+'_sd'] = x.mean(), x.std(ddof=1)
                for q in BASE:
                    z = np.array([float(r['pooled_'+q]) for r in group])
                    assert np.all((z >= 0) & (z <= 1))
                    out['pooled_'+q] = z.mean()
                yield out


def comparisons(summary, folder):
    targets = {(r['dataset'], r['variant'], r['metric']): float(r['mean'])
               for r in read(ROOT/'reference/kais_targets.csv') if r['table'] == '6'}
    old = {(r['protocol'], r['dataset'], r['arm']): r
           for r in read(folder/'code_summary.csv')}
    for r in summary:
        p, n, a = r['protocol'], r['dataset'], r['arm']
        if a in FORMATS:
            for q in BASE:
                paper = targets[n, a, q]
                v2 = float(old[PROTOCOLS[BUDGETS.index(p)], n, a][q])
                yield dict(protocol=p, dataset=n, arm=a, metric=q, paper=paper, v2=v2,
                           observed=r[q], sd=r[q+'_sd'], delta_v2=r[q]-v2,
                           delta_paper=r[q]-paper, met=int(r[q] >= paper))


def describe(gaps):
    x = np.asarray(gaps)
    return (f'{(x>1e-12).sum()}/{(abs(x)<=1e-12).sum()}/{(x< -1e-12).sum()}'
            f' mean {x.mean():+.7f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path)
    ap.add_argument('--results', type=Path, default=ROOT/'results')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if not __debug__ or (args.raw and not args.output):
        ap.error('Run with assertions enabled and use --output when providing --raw')
    rows = list(score_files(args.raw)) if args.raw else read(args.results/'adaptive_fits.csv')
    summary = list(summarize(rows))
    comp = list(comparisons(summary, args.results))
    assert len(rows) == 650 and len(comp) == 120
    for name, values in [('fits', rows), ('summary', summary), ('comparison', comp)]:
        path = f'adaptive_{name}.csv'
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            write(args.output/path, values)
        else:
            verify(values, read(args.results/path))
    for p in BUDGETS:
        c = [r for r in comp if r['protocol'] == p]
        print(p, 'met', sum(r['met'] for r in c), 'of', len(c),
              'vs V2', describe([r['delta_v2'] for r in c]))
        means = {(r['dataset'], r['arm']): r for r in summary if r['protocol'] == p}
        for a in FORMATS:
            for ctrl in ('global'+a, 'noLocal'+a, 'frozen'+a, 'warm'):
                print(a, 'vs', ctrl, describe([means[n, a][q]-means[n, ctrl][q]
                                              for n in TASKS for q in BASE]))
        print('minimum margin', min(c, key=lambda r: r['delta_paper']))
    print('PASS 650 held-out rows and 120 matched comparisons')


if __name__ == '__main__':
    main()
