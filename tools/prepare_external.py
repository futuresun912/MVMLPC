"""Prepare optional EMO-DB 535 and Yahoo 8 from the pinned source archives."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat, savemat, wavfile
from scipy.sparse import csc_matrix, issparse

DATA = Path(__file__).resolve().parents[1]/'data'
HASHES = {
    'emodb535': '1f704611f36ed06a1b33df5c258aee401d734c3ce8a0a9bac32ae38e2a68afa7',
    'yahoo8': '791571b8d18b1a5cb676904513cd468ae667da04a3f47b5571a215d8c1f94234',
}


def emodb(z):
    import opensmile
    from python_speech_features import mfcc
    sm = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                         feature_level=opensmile.FeatureLevel.Functionals)
    files = sorted(s for s in z.namelist() if s.endswith('.wav'))
    if len(files) != 535:
        raise ValueError('Expected 535 waveforms')
    x = np.empty((1, 2), object)
    x[0, 0], x[0, 1] = np.empty((535, 88)), np.empty((535, 13))
    y, speakers = np.zeros((535, 7)), np.zeros((535, 1), dtype=int)
    for i, path in enumerate(files):
        sr, w = wavfile.read(BytesIO(z.read(path)))
        if sr != 16000 or w.ndim != 1 or w.dtype != np.int16:
            raise ValueError(path)
        w = w.astype(np.float32)/32768
        x[0, 0][i] = sm.process_signal(w, sr).to_numpy()[0]
        x[0, 1][i] = mfcc(w, samplerate=sr, numcep=13, appendEnergy=False).mean(axis=0)
        name = Path(path).name
        y[i, 'WLEAFTN'.index(name[5])] = 1
        speakers[i, 0] = int(name[:2])
    return dict(X=x, Y=y, speakers=speakers)


def yahoo(z):
    x = np.empty((1, 2), object)
    y = np.loadtxt(z.open('dataset/train/train_y.csv'), delimiter=',')
    if not np.isin(y, [-1, 1]).all():
        raise ValueError('Expected signed training labels')
    for i, view in enumerate(('com', 'cont')):
        with z.open(f'dataset/train/train_{view}.csv') as stream:
            x[0, i] = csc_matrix(np.loadtxt(stream, delimiter=','))
    return dict(X=x, Y=(y == 1).astype(float))


def check(name, data):
    x, y = data['X'].ravel(), data['Y']
    if name == 'emodb535':
        dims = (535, 7, 88, 13)
        speakers = data['speakers'].ravel()
        assert len(speakers) == 535 and len(np.unique(speakers)) == 10
        assert (y.sum(1) == 1).all()
    else:
        dims = (8157, 8, 5039, 5297)
        assert y.sum() == 11732 and (y.sum(1) == 0).sum() == 53
    n, labels, a, b = dims
    assert y.shape == (n, labels) and np.isin(y, [0, 1]).all()
    assert [v.shape for v in x] == [(n, a), (n, b)]
    assert all(np.isfinite(v.data if issparse(v) else v).all() for v in x)
    print('Checked supplementary data', name, dims)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--emodb535', type=Path)
    ap.add_argument('--yahoo8', type=Path)
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()
    if not __debug__ or (args.verify_only and (args.emodb535 or args.yahoo8)):
        ap.error('Enable assertions and use --verify-only without source archives')
    for name, reader in [('emodb535', emodb), ('yahoo8', yahoo)]:
        path = DATA/(name+'.mat')
        src = getattr(args, name)
        if src:
            if path.exists():
                raise FileExistsError(f'Refusing to overwrite {path}')
            with src.open('rb') as f:
                sha = hashlib.sha256()
                for block in iter(lambda: f.read(2**20), b''):
                    sha.update(block)
            if sha.hexdigest() != HASHES[name]:
                raise ValueError(f'Unexpected {name} archive')
            with ZipFile(src) as z:
                data = reader(z)
            check(name, data)
            DATA.mkdir(exist_ok=True)
            savemat(path, data, do_compression=True)
        elif args.verify_only or not (args.emodb535 or args.yahoo8):
            check(name, loadmat(path))


if __name__ == '__main__':
    main()
