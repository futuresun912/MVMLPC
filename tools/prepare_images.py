"""Build split-specific Pascal07 and MIRFlickr views for MVMLPC.

Use a local directory with the two original *_six_view.mat release files or
omit --input to fetch them. Each output preserves row order, stores single
precision training-only PCA scores X and their fitted coordinate system, plus
double labels Y. The compact benchmark uses up to the first 80
columns of each X[v]. No separate fit or duplicate copy is needed.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np
from scipy.io import loadmat, savemat
from scipy.linalg import blas, eigh

DATA = Path(__file__).resolve().parents[1] / 'data'
ROOT = 'https://github.com/RowanLi/IMVML-Benchmark/releases/download/datasets-v1.0/'
SOURCES = {
    'pascal07': (9963, 20, '0ec0acf6ccc378baee52f30aa5cd9ffe1d187932003f2b3da3f2f0f6781c1826'),
    'mirflickr': (25000, 38, '0c1cb271f8a0f54cd15a2fe6ffaf0bb047f56374a42b6df81a9e6d9bcf196684'),
}
WIDTHS = [100, 1000, 512, 4096, 4096, 4096]
VIEWS = ['DenseHue', 'DenseSift', 'Gist', 'Hsv', 'Rgb', 'Lab']


def acquire(name, folder, fetch):
    filename = name + '_six_view.mat'
    path = folder / filename
    if fetch:
        with urlopen(ROOT + filename, timeout=180) as source, path.open('wb') as dest:
            copyfileobj(source, dest)
    digest = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            digest.update(block)
    if digest.hexdigest() != SOURCES[name][2]:
        raise ValueError(f'Unexpected checksum for {path}')
    return path


def transform(raw, gist=False):
    """Per-image square root of relative histogram counts. Preserve Gist."""
    x = np.array(raw, dtype=np.float32, order='C', copy=True)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite image descriptor')
    if not gist:
        if x.min() < 0:
            raise ValueError('Negative histogram bin')
        sums = x.sum(axis=1, keepdims=True, dtype=np.float64)
        np.divide(x, sums, out=x, where=sums > 0)
        np.sqrt(x, out=x)
    return x


def fit_pca(x, train, limit=128):
    """Leading eigenvectors of the training scatter, sorted by variance."""
    n, d = x.shape
    k = min(len(train) - 1, d, limit)
    a = x[train]
    mean = a.mean(axis=0, dtype=np.float64).astype(np.float32)
    a -= mean
    scatter = blas.ssyrk(1.0, a.T, lower=1)
    del a
    total = np.trace(scatter, dtype=np.float64)
    if total <= 0:
        raise ValueError('No variance in training view')
    values, vectors = eigh(scatter, lower=True, overwrite_a=True,
                           subset_by_index=(d-k, d-1))
    ratio = np.cumsum(values[::-1], dtype=np.float64) / total
    width = min(k, 1 + int(np.searchsorted(ratio, 0.9)))
    basis = np.ascontiguousarray(vectors[:, ::-1][:, :width])
    # Anchor signs to avoid arbitrary sign differences across LAPACK builds.
    basis *= np.sign(basis[np.abs(basis).argmax(0), np.arange(width)])
    scores = np.empty((n, width), np.float32)
    for i in range(0, n, 2048):
        scores[i:i+2048] = (x[i:i+2048] - mean) @ basis
    return scores, mean, basis, ratio[:width]


def prepare(name, path, splits, output):
    n, labels, digest = SOURCES[name]
    data = loadmat(path, variable_names=['X', 'label'])
    y = data['label'].astype(float)
    if y.shape != (n, labels) or not np.isin(y, [0, 1]).all():
        raise ValueError('Unexpected labels')
    raw = data['X']
    if raw.shape != (1, 6) or [x.shape for x in raw[0]] != [(n,d) for d in WIDTHS]:
        raise ValueError('Unexpected image views')
    for split in splits:
        seed = 272000 + split
        perm = np.random.default_rng(seed).permutation(n)
        train = perm[:int(.6*n+.5)]
        a = {key: np.empty((1, 6), object) for key in ('X','mu','basis','cumulative')}
        for v, label in enumerate(VIEWS):
            x = transform(raw[0, v], gist=(label == 'Gist'))
            scores, mean, basis, ratio = fit_pca(x, train)
            del x
            for key, value in zip(('X','mu','basis','cumulative'), (scores, mean, basis, ratio)):
                a[key][0, v] = value
            print(name, split, label, scores.shape[1], f'{ratio[-1]:.4f}', flush=True)
        width = np.array([z.shape[1] for z in a['X'][0]])
        retained = np.array([r[-1] for r in a['cumulative'][0]])
        a.update(Y=y, width=width, width64=np.minimum(width,64), variance=retained,
                 reached90=(retained >= .9), seed=seed, perm=perm+1,
                 ntrain=len(train), nvalid=int(.8*n+.5)-len(train), source_sha256=digest)
        dest = output / f'{name}_{split}.mat'
        tmp = dest.with_suffix('.tmp')
        savemat(tmp, a, appendmat=False)
        tmp.replace(dest)
        print('Saved', dest, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, help='Directory of source MAT files')
    p.add_argument('--output', type=Path, default=DATA)
    p.add_argument('--dataset', choices=list(SOURCES), nargs='+', default=list(SOURCES))
    p.add_argument('--splits', type=int, choices=range(1,6), nargs='+', default=list(range(1,6)))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        for name in args.dataset:
            path = acquire(name, args.input or Path(tmp), args.input is None)
            prepare(name, path, args.splits, args.output)
