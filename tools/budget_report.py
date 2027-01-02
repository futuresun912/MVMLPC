"""Audit full and capped V7 with matched holdouts, controls and fixed targets."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from adaptive_report import pooled, describe
from audit import BASE, ROOT, read, write
from press_report import BUDGETS, CONTROLS, FORMATS, RESULTS, SPLITS, TASKS, key_by
from shrink_report import MODELS, replay, parse
from transfer_report import verify


def soft(y, v, s):
    rule = pooled(y, v, s)
    n = len(v)
    for j, raw in enumerate(s.T):
        p = v[:, j].sum()
        if p == 0 or p == n or np.ptp(raw) == 0:
            continue
        order = np.argsort(-raw, kind='stable')
        z = raw[order]
        ends = np.flatnonzero(np.r_[z[1:] != z[:-1], True])
        hit = np.cumsum(v[order, j])[ends]
        quality = 1.8*hit/(ends+1+.8*p)
        mass = np.exp((quality-quality.max())*(16*np.sqrt(p)))
        target = (np.average(z[ends], weights=mass)-rule['offset'][j])/rule['scale'][j]
        old = rule['threshold'][j]
        rule['threshold'][j] += (.6*n/(n+256))*(target-old)
    return rule


def compare(fits, folder):
    rows = key_by(fits, ('protocol','dataset','split','format','model'))
    v6 = key_by(read(folder/'shrink_fits.csv'), ('protocol','dataset','split','format','model'))
    saved = key_by(read(folder/'budget_replay.csv'), ('protocol','dataset','split','format'))
    direct = key_by(read(folder/'shrink_direct.csv'), ('protocol','dataset','split','format'))
    targets = {(r['dataset'],r['variant'],r['metric']): float(r['mean'])
               for r in read(ROOT/'reference/kais_targets.csv') if r['table']=='6'}
    assert len(rows)==len(v6)==1050 and len(saved)==len(direct)==150
    errors = []
    for p, n, k, f in product(BUDGETS, TASKS, SPLITS, FORMATS):
        key = p,n,str(k),f
        for arm in MODELS:
            new = rows[p,n,k,f,arm]
            assert all(0 <= new[q] <= 1 for q in BASE)
            assert abs(new['auc']-float(v6[key+(arm,)]['auc'])) < 1e-12
        r = saved[key]
        assert abs(float(r['gain'])-float(direct[key]['gain'])) < 1e-9
        errors.extend(abs(rows[p,n,k,f,'press'][q]-float(r[q])) for q in BASE)
    assert np.isfinite(errors).all() and max(errors) < 1e-11
    print('V7 replay cross-check, max metric error',max(errors))
    table = []
    for p, n, f, q in product(BUDGETS,TASKS,FORMATS,BASE):
        new = np.array([rows[p,n,k,f,'press'][q] for k in SPLITS])
        prev = np.array([float(v6[p,n,str(k),f,'press'][q]) for k in SPLITS])
        target = targets[n,f,q]
        delta = new-prev
        controls = {a: np.mean([rows[p,n,k,f,a][q] for k in SPLITS]) for a in CONTROLS}
        table.append(dict(protocol=p, dataset=n, format=f, metric=q, paper=target,
                          v6=prev.mean(), observed=new.mean(), sd=new.std(ddof=1),
                          delta_v6=delta.mean(), sd_delta=delta.std(ddof=1),
                          delta_paper=new.mean()-target, met=int(new.mean()>=target),
                          **controls))
    for p in BUDGETS:
        g = [x for x in table if x['protocol']==p]
        low = min(g,key=lambda x:x['delta_paper'])
        print(p, 'matched',sum(x['met'] for x in g),'of',len(g),
              'minimum', *(low[k] for k in ('dataset','format','metric','delta_paper')))
        for a in ('v6',)+CONTROLS:
            print('vs',a,describe([x['observed']-x[a] for x in g]))
        for field, keys in [('metric',BASE),('dataset',TASKS)]:
            for s in keys:
                sub = [x for x in g if x[field]==s]
                print(s, *(round(np.mean([x[z] for x in sub]),7) for z in ('v6','observed')),
                      describe([x['delta_v6'] for x in sub]))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--press',type=Path)
    parser.add_argument('--response',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--results',type=Path,default=RESULTS)
    args = parser.parse_args()
    raw = (args.press,args.response)
    if not __debug__ or (any(raw) and not all(raw+(args.output,))):
        parser.error('Enable assertions. Raw replay requires --press, --response and --output.')
    if args.press:
        fits = [r for n,k in product(TASKS,SPLITS)
                for r in replay(n,k,args.press,args.response,soft)]
    else:
        fits = parse(read(args.results/'budget_fits.csv'))
    means = compare(fits,args.results)
    for name, records in [('budget_fits.csv',fits),('budget_comparison.csv',means)]:
        if args.output:
            args.output.mkdir(exist_ok=True,parents=True)
            write(args.output/name,records)
        else:
            verify(records,read(args.results/name))
    print('PASS 1050 held-out records, 150 Octave replays and 120 V7 comparisons')


if __name__=='__main__':
    main()
