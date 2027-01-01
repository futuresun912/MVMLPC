"""Build or verify the Scene and Plant matrices in the original row order."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat, savemat

from prepare_data import BASE, fingerprint

DATA = Path(__file__).resolve().parents[1] / 'data'
INPUTS = {
    'scene.rar': ('https://sourceforge.net/projects/mulan/files/datasets/scene.rar/download',
                  '8dae3b1bb244544ff478dd85980fc92d8e6472b4b68dbc2fc915ceeb4d5f1bcc'),
    'plant.zip': ('https://www.uco.es/grupos/kdis/MLLResources/ucobigfiles/Datasets/Full/PlantPseAAC_Mulan.zip',
                  '221ecc9134f6986fa2e48137240583fa4167c13776fdc09100f3ca7068b9615a'),
}
EXPECTED = {
    'scene': (2407, 294, 6, '6abd0599a1adf22da6481bc3b17453b19e7aaa44823a9d86694f2c86d5da9f11'),
    'plant': (978, 440, 12, '26b0a8af1912d25a856577ba70b7c3a0d1fdd7160344e127af478b40a03cf8ac'),
}


def archive(name, directory):
    url, digest = INPUTS[name]
    if directory:
        raw = (directory / name).read_bytes()
        if sha256(raw).hexdigest() == digest:
            return raw
        raise ValueError(f'Archive checksum failed for {name}')
    urls = [BASE + name, url] if name == 'scene.rar' else [url]
    for source in urls:
        try:
            with urlopen(source, timeout=90) as response:
                raw = response.read(8_000_000)
        except OSError:
            if source == urls[-1]:
                raise
            continue
        if sha256(raw).hexdigest() == digest:
            return raw
    raise ValueError(f'Archive checksum failed for {name}')


def convert(name, directory):
    if name == 'scene':
        import libarchive
        with libarchive.memory_reader(archive('scene.rar', directory)) as a:
            data = next(b''.join(e.get_blocks()) for e in a if e.pathname == 'scene.arff')
        return np.loadtxt(BytesIO(data.split(b'@data')[1]), delimiter=',')
    with ZipFile(BytesIO(archive('plant.zip', directory))) as z:
        text = z.read('PlantPseAAC.arff').decode().split('@data')[1].strip()
    rows = text.splitlines()
    xy = np.zeros((len(rows), 452))
    for i, row in enumerate(rows):
        for pair in row.strip().strip('{}').split(','):
            j, x = pair.split()
            xy[i, int(j)] = float(x)
    return xy


def prepare(name, directory=None, verify_only=False):
    n, d, labels, digest = EXPECTED[name]
    path = DATA / (name + '.mat')
    if verify_only or path.exists():
        a = loadmat(path, variable_names=['X', 'Y'])
        x, y = a['X'], a['Y']
    else:
        xy = convert(name, directory)
        x, y = xy[:, :d], xy[:, d:]
    if x.shape != (n, d) or y.shape != (n, labels) or fingerprint(x, y) != digest:
        raise ValueError(f'Unexpected matrix values or dimensions for {name}')
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=DATA) as tmp:
            f = Path(tmp) / path.name
            savemat(f, dict(X=x, Y=y), do_compression=True)
            f.replace(path)
    print(name, n, d, labels, int(y.sum()), flush=True)


if __name__ == '__main__':
    for dataset in EXPECTED:
        prepare(dataset, Path(sys.argv[1]) if len(sys.argv) > 1 else None)
