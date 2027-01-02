"""Compare V4 with V3, Table 6, and same-core linear code transfer."""
import argparse
from pathlib import Path

import numpy as np

from adaptive_report import (BASE, BUDGETS, FORMATS, RESPONSE, ROOT, TASKS,
                             describe, read, score_files, summarize, verify, write)


def compare(summary, folder):
    v3 = {(r['protocol'], r['dataset'], r['arm']): r
          for r in read(folder/'adaptive_summary.csv')}
    targets = {(r['dataset'], r['variant'], r['metric']): float(r['mean'])
               for r in read(ROOT/'reference/kais_targets.csv') if r['table'] == '6'}
    current = {(r['protocol'], r['dataset'], r['arm']): r for r in summary}
    for p, old in zip(RESPONSE, BUDGETS):
        for n in TASKS:
            for a in FORMATS:
                row = current[p, n, a]
                for q in BASE:
                    x = row[q]
                    paper = targets[n, a, q]
                    ref = float(v3[old, n, a][q])
                    linear = current[p, n, 'linear'+a][q]
                    yield dict(protocol=p, dataset=n, arm=a, metric=q, paper=paper,
                               v3=ref, linear=linear, observed=x, sd=row[q+'_sd'],
                               delta_v3=x-ref, delta_linear=x-linear,
                               delta_paper=x-paper, met=int(x >= paper))


def paired_effects(by):
    """Split-wise differences before averaging. Holdouts can overlap."""
    for p in RESPONSE:
        for name in TASKS:
            for a in FORMATS:
                for control in ('linear'+a, 'global'+a, 'noLocal'+a, 'frozen'+a, 'warm'):
                    for q in BASE:
                        delta = np.array([float(by[p, name, a, k][q])
                                          - float(by[p, name, control, k][q])
                                          for k in range(1, 6)])
                        yield dict(protocol=p, dataset=name, arm=a, control=control,
                                   metric=q, paired_mean=delta.mean(), paired_sd=delta.std(ddof=1),
                                   wins=int((delta > 1e-12).sum()),
                                   ties=int((np.abs(delta) <= 1e-12).sum()),
                                   losses=int((delta < -1e-12).sum()))


def report(comp, summary):
    for p in RESPONSE:
        cells = [r for r in comp if r['protocol'] == p]
        table = {(r['dataset'], r['arm']): r for r in summary if r['protocol'] == p}
        print(p, 'met', sum(r['met'] for r in cells), 'of', len(cells))
        for key in ('v3', 'linear'):
            print('vs', key, describe([r['delta_'+key] for r in cells]))
        for a in FORMATS:
            for c in ('linear'+a, 'global'+a, 'noLocal'+a, 'frozen'+a, 'warm'):
                diffs = [table[n, a][q]-table[n, c][q] for n in TASKS for q in BASE]
                print(a, 'vs', c, describe(diffs))
        worst = min(cells, key=lambda r: r['delta_paper'])
        print('Smallest margin', worst['dataset'], worst['arm'], worst['metric'],
              float(worst['delta_paper']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw', type=Path)
    ap.add_argument('--results', type=Path, default=ROOT/'results')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if not __debug__ or (args.raw and not args.output):
        ap.error('Enable assertions and use --output with --raw')
    rows = (list(score_files(args.raw, response=True)) if args.raw
            else read(args.results/'response_fits.csv'))
    stats = list(summarize(rows, response=True))
    comp = list(compare(stats, args.results))
    assert len(rows) == 800 and len(comp) == 120
    by = {(r['protocol'], r['dataset'], r['arm'], int(r['split'])): r for r in rows}
    for (p, n, a, k), row in by.items():
        other = by[RESPONSE[1], n, a, k]
        assert float(row['gain']) == float(other['gain'])
        if a in FORMATS and float(row['gain']) == 0:
            for c in ('noLocal', 'frozen'):
                ref = by[p, n, c+a, k]
                np.testing.assert_allclose([float(row[q]) for q in BASE],
                                           [float(ref[q]) for q in BASE], atol=1e-12, rtol=0)
    effects = list(paired_effects(by))
    assert len(effects) == 600
    for name, values in [('fits', rows), ('summary', stats), ('comparison', comp),
                         ('effects', effects)]:
        file = f'response_{name}.csv'
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            write(args.output/file, values)
        else:
            verify(values, read(args.results/file))
    report(comp, stats)
    print('PASS 800 protocol-specific rows and 120 comparisons')


if __name__ == '__main__':
    main()
