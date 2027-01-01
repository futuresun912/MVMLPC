"""Check prepared image files and print retained variance per view as CSV."""
from hashlib import sha256
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from prepare_images import DATA, SOURCES, VIEWS, WIDTHS


LABELS = {
    'pascal07': '1d536782ab50f2d8a167ef33c1e15f289de5f423e832dfcd71954719ae4134d5',
    'mirflickr': '4b2e0425c0ca115446498282de3298b13e1b1e4f1cf560b0dbab1d0ba70d73e4',
}


def check(folder, name, split, prefix):
    n, labels, digest = SOURCES[name]
    p = folder / f'{name}_{split}.mat'
    d = loadmat(p)
    if d['source_sha256'].item() != digest:
        raise ValueError(f'Unexpected source in {p}')
    perm = np.random.default_rng(272000 + split).permutation(n)
    np.testing.assert_array_equal(d['perm'].ravel(), perm + 1)
    train = perm[:int(.6 * n + .5)]
    if d['ntrain'].item() != train.size or d['nvalid'].item() + train.size != int(.8 * n + .5):
        raise ValueError(f'Unexpected split sizes in {p}')
    y = d['Y']
    if y.shape != (n, labels) or not np.isin(y, [0., 1.]).all():
        raise ValueError(f'Invalid labels in {p}')
    if sha256(y.astype('u1').tobytes()).hexdigest() != LABELS[name]:
        raise ValueError(f'Label content or row order mismatch in {p}')
    for i, view in enumerate(VIEWS):
        w = int(d['width'][0,i])
        b = d['basis'][0,i]
        r = d['cumulative'][0,i].ravel()
        x = d['X'][0,i]
        if (x.shape != (n,w) or b.shape != (WIDTHS[i],w) or r.shape != (w,) or
                not np.isfinite(x).all() or not np.isfinite(r).all() or
                not np.isfinite(b).all() or not np.isfinite(d['mu'][0,i]).all()):
            raise ValueError(f'Bad PCA shape or entries at {p} {view}')
        np.testing.assert_allclose(b.T @ b, np.eye(w), atol=5e-5)
        scores = x[train]
        np.testing.assert_allclose(scores.mean(axis=0), 0., atol=1e-5)
        if w != min(128, np.searchsorted(r, .90) + 1) or np.any(np.diff(r) < 0):
            raise ValueError(f'Unexpected truncation at {p} {view}')
        var = scores.var(axis=0, dtype=float)
        np.testing.assert_allclose(var.cumsum()/var.sum(), r/r[-1], atol=3e-6)
        short = min(w,prefix)
        yield (name,split,view,w,r[-1],short,r[short-1])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--prefix', type=int, choices=range(1,129), default=80, metavar='WIDTH')
    p.add_argument('--dataset', choices=list(SOURCES), nargs='+', default=list(SOURCES))
    p.add_argument('--splits', type=int, choices=range(1,6), nargs='+', default=list(range(1,6)))
    args = p.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['dataset','split','view','width','variance','prefix_width','prefix_variance'])
    for name in args.dataset:
        for split in args.splits:
            writer.writerows(check(args.data, name, split, args.prefix))
