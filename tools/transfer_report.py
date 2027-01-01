"""Audit tensor-code transfer and compare protocol-matched results.

With --raw, recompute metrics from individual MAT outcomes. Without --raw,
check the shipped aggregate tables from the per-split CSV only.
"""
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.io import loadmat
from audit import ROOT, BASE, AUX, labels, metric, classify, read, write

TASKS = ('emotions', 'plant', 'scene', 'pascal07', 'mirflickr')
ARMS = ('TT', 'TR', 'CP', 'global', 'noLocal')
PROTOCOLS = ('balanced', 'refit_balanced')


def score_files(raw):
    for name in TASKS:
        for k in range(1, 6):
            d = loadmat(raw/f'{name}_{k}.mat', simplify_cells=True)
            assert (d['name'], d['split']) == (name, k)
            y, order = labels(name, k)
            i, j, t = np.split(order-1, [int(.6*len(y)+.5), int(.8*len(y)+.5)])
            for key, expected in zip('IJT', [i, j, t]):
                np.testing.assert_array_equal(d[key]-1, expected)
            assert set(d['rows']) == set(ARMS)
            assert np.array_equal(d['rows']['TT']['zero'],d['rows']['noLocal']['zero'])
            for arm in ARMS:
                z = d['rows'][arm]
                gain, rule = z['gain'], z['rule']
                assert gain in (0, .25, .5, 1, 2)
                assert bool(rule['atleastone']) == bool(y[i].any(1).all())
                assert np.all(rule['scale'] > 0)
                assert np.isfinite(z['val']).all() and z['val'].shape == y[j].shape
                np.testing.assert_allclose(z['val'], z['gv']+gain*z['lv'], atol=2e-13)
                if arm == 'global':
                    assert gain == 1 and not np.any(z['lv'])
                if arm == 'noLocal':
                    assert gain == 0
                    for key in ['gv', 'lv', 'objective', 'objective80']:
                        np.testing.assert_array_equal(z[key], d['rows']['TT'][key])
                for tag, s, h, obj in zip(PROTOCOLS, ['test','refit'], ['H','H80'],
                                          ['objective','objective80']):
                    f = np.atleast_1d(z[obj])
                    assert np.all(np.isfinite(f)) and np.all(np.diff(f) <= 1e-8)
                    decision = classify((z[s]-rule['offset'])/rule['scale'], rule)
                    np.testing.assert_array_equal(z[h], decision)
                    yield dict(protocol=tag, dataset=name, split=k, arm=arm, gain=gain,
                               **metric(y[t], z[s], decision))


def aggregate(rows):
    assert len(rows) == 250
    by = defaultdict(list)
    for r in rows:
        by[r['protocol'],r['dataset'],r['arm']].append(r)
    summary = []
    for p in PROTOCOLS:
        for n in TASKS:
            for a in ARMS:
                group = by[p,n,a]
                assert sorted(int(r['split']) for r in group) == list(range(1,6))
                x = dict(protocol=p, dataset=n, arm=a, splits=5)
                for q in BASE + AUX + ['gain']:
                    v = np.array([float(r[q]) for r in group])
                    assert np.isfinite(v).all()
                    x[q], x[q+'_sd'] = v.mean(), v.std(ddof=1)
                summary.append(x)
    return summary


def compare(summary, reference):
    targets = {(r['dataset'],r['variant'],r['metric']):float(r['mean'])
               for r in read(ROOT/'reference/kais_targets.csv') if r['table']=='6'}
    old = {(r['protocol'],r['dataset'],r['arm']):r
           for r in read(reference/'alternate_summary.csv') if r['method']=='MVMLPC'}
    for r in summary:
        p,n,a = r['protocol'], r['dataset'], r['arm']
        if a not in ('TT','TR','CP'):
            continue
        for q in BASE:
            baseline = float(old[p,n,a][q])
            target = targets[n,a,q]
            yield dict(protocol=p, dataset=n, arm=a, metric=q, paper=target, weber=baseline,
                       observed=r[q], sd=r[q+'_sd'], delta_weber=r[q]-baseline,
                       delta_paper=r[q]-target, met=int(r[q]>=target))


def verify(got, saved):
    assert len(got)==len(saved)
    for r, s in zip(got, saved):
        assert r.keys()==s.keys()
        for k,v in r.items():
            if str(v) != s[k]:
                np.testing.assert_allclose(float(v), float(s[k]), rtol=1e-12, atol=1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path)
    ap.add_argument('--results', type=Path, default=ROOT/'results')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error('Run without -O so checks are enabled')
    if args.raw and not args.output:
        ap.error('Use --output to choose where to write a new run')
    rows = list(score_files(args.raw)) if args.raw else read(args.results/'code_fits.csv')
    summary = aggregate(rows)
    comp = list(compare(summary,args.results))
    assert len(comp)==120
    for name, values in [('code_fits',rows),('code_summary',summary),('code_comparison',comp)]:
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            write(args.output/(name+'.csv'), values)
        else:
            verify(values, read(args.results/(name+'.csv')))
    for p in PROTOCOLS:
        c=[r for r in comp if r['protocol']==p]
        print(p, 'met',sum(r['met'] for r in c),'of',len(c),
              'average delta vs previous', np.mean([r['delta_weber'] for r in c]))
        means={(r['dataset'],r['arm']):r for r in summary if r['protocol']==p}
        for ctrl in ['global','noLocal']:
            gaps=np.array([means[n,'TT'][q]-means[n,ctrl][q] for n in TASKS for q in BASE])
            print('TT vs', ctrl, 'wins/ties/losses',sum(gaps>1e-12),
                  sum(abs(gaps)<=1e-12),sum(gaps< -1e-12), 'mean',gaps.mean())
    print('PASS 250 held-out rows, 120 matched comparisons')


if __name__=='__main__':
    main()
