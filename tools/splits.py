"""Label-independent, one-based holdouts for MATLAB and Octave."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

REF = Path(__file__).resolve().parents[1] / 'reference'
SIZES = (535, 595, 645, 593, 662, 978, 6000, 2417, 2407, 8157, 9963, 25000)


def indices(n):
    return np.column_stack([
        np.random.default_rng(272000 + s).permutation(n) + 1 for s in range(1, 6)
    ])


def ensure(n, verify_only=False):
    """Reject conflicting permutations rather than silently changing a study."""
    path = REF / f'split_{n}.csv'
    order = indices(n)
    if path.exists() or verify_only:
        if not np.array_equal(np.loadtxt(path, delimiter=','), order):
            raise ValueError(f'Unexpected permutations in {path}')
    else:
        REF.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=REF) as tmp:
            f = Path(tmp) / path.name
            np.savetxt(f, order, fmt='%d', delimiter=',')
            f.replace(path)


if __name__ == '__main__':
    for n in SIZES:
        ensure(n)
