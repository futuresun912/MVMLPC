"""Build and verify the six ICDM 2023 MLPC datasets.

From MLPC/ run:
    python -m pip install numpy scipy libarchive-c
    python tools/prepare_data.py
    python tools/prepare_data.py --verify-only

Only unpacking RARs requires libarchive-c and a system libarchive with RAR
support. Pre-extracted files may be supplied with --arff-dir instead. This is a
reader for the specific, checksummed MULAN files, not a general ARFF reader.
See https://mulan.sourceforge.net/datasets-mlc.html for dataset references.
This script does not assign or change the original datasets' usage terms.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from scipy import io, sparse

BASE = "https://downloads.sourceforge.net/project/mulan/datasets/"
# N, D, L, positive label assignments, distinct label sets
EXPECTED = {
    "birds": (645, 260, 19, 654, 133),
    "emotions": (593, 72, 6, 1108, 27),
    "genbase": (662, 1186, 27, 829, 32),
    "medical": (978, 1449, 45, 1218, 94),
    "rcv1s2": (6000, 47236, 101, 15805, 954),
    "yeast": (2417, 103, 14, 10241, 198),
}
ARCHIVES = {
    "birds": "0940fadbeb1be8050404f18da8b0f038b62680153c7b3db4f49f372623d032c0",
    "emotions": "0501053829a00b3c368b150b55bbbfcd2ddb153b8eba788021b521e764c4739f",
    "genbase": "e325d4a711a18ee486670c385de90a59e757d0d2f53d42bae96abff79e88188e",
    "medical": "7b773528f58a918dc82c1f71cc30c036949f691fd6c4ad02e836448f511dbfa1",
    "rcv1s2": "a1a88b1ef7391a133c2c6f705b8e2211b5a8a57a2f6f8ea0d9ba9d4cf0d2a76c",
    "yeast": "d795520e33e4c8e3449359f9d39e20cf194da76c18c423f6f779142e15e6a684",
}
MATRICES = {
    "birds": "4679f88e8d2986723ec0eb0af4b52773c2d28f83337dfaff6cdc01d69fa8f64a",
    "emotions": "1d73a1b0aa71156817ffe08fcf51bf3b0a58f19e81337c3fb437a6a7ff0bfa99",
    "genbase": "07108e079429243fa39bee67eccedd6a39d5b8fb72b2cb6f530b0e840b8c6ff7",
    "medical": "f28a416281563720b8b84f2ec70fcc6f47604cb035f57f49f060cbcf6340e4bb",
    "rcv1s2": "8918af783597f2670171ccc04b93e795664c32bdfa070b811d4d6eee8d95e31f",
    "yeast": "110fc7522f92253a1a299d3e2e45e46dc50f6baf58edc18084613437a86cffe4",
}


def stem(name):
    return "rcv1subset2" if name == "rcv1s2" else name


def members(name):
    # Birds does not have a union file. Keep all rows, including empty label sets.
    return (
        ("birds-train.arff", "birds-test.arff")
        if name == "birds"
        else (stem(name) + ".arff",)
    )


def download(name, archive_dir):
    file = stem(name) + ".rar"
    if archive_dir:
        payload = (archive_dir / file).read_bytes()
    else:
        for attempt in range(3):
            try:
                with urlopen(BASE + file, timeout=150) as response:
                    payload = response.read(8_000_000)
                if sha256(payload).hexdigest() == ARCHIVES[name]:
                    break
            except OSError:
                if attempt == 2:
                    raise
            time.sleep(1 + attempt)
    if sha256(payload).hexdigest() != ARCHIVES[name]:
        raise ValueError(
            f"Unexpected SHA-256 for {file}. Check the source version or supply --arff-dir."
        )
    return payload


def read_members(name, args):
    if args.arff_dir:
        return [(args.arff_dir / f).read_bytes() for f in members(name)]
    try:
        import libarchive
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Install libarchive-c and system libarchive, or supply --arff-dir."
        ) from exc
    files = {}
    # Read only known members in memory. Never extract archive paths.
    with libarchive.memory_reader(download(name, args.archive_dir)) as archive:
        for entry in archive:
            if entry.pathname in members(name):
                if entry.size > 10_000_000 or entry.pathname in files:
                    raise ValueError("Unexpected archive entry")
                files[entry.pathname] = b"".join(entry.get_blocks())
    return [files[f] for f in members(name)]


def convert(name, payload):
    _, d, labels, _, _ = EXPECTED[name]
    header, raw = re.split(rb"(?im)^@data\s*$", payload, maxsplit=1)
    if len(re.findall(rb"(?im)^@attribute\s+", header)) != d + labels:
        raise ValueError("Unexpected ARFF width")
    if name in ("medical", "rcv1s2"):
        values, indices, ptr = [], [], [0]
        for row in raw.strip().splitlines():
            row = row.strip()
            if not row.startswith(b"{") or not row.endswith(b"}"):
                raise ValueError("Expected sparse ARFF")
            for pair in row[1:-1].split(b","):
                if pair.strip():
                    idx, value = pair.split()
                    j = int(idx)
                    if not 0 <= j < d + labels:
                        raise ValueError("Invalid column index")
                    indices.append(j)
                    values.append(float(value))
            ptr.append(len(indices))
        mat = sparse.csr_matrix(
            (values, indices, ptr), shape=(len(ptr) - 1, d + labels)
        )
        return mat[:, :d], mat[:, d:].toarray()
    if name == "genbase":
        # The unordered protein accession is unique per row. It has no usable
        # information for a new sample. Zero it and retain the original width.
        raw = b"\n".join(
            b"0," + line.partition(b",")[2] for line in raw.strip().splitlines()
        )
        raw = raw.replace(b"YES", b"1").replace(b"NO", b"0")
    mat = np.loadtxt(BytesIO(raw), delimiter=",")
    x = mat[:, :d]
    # Birds' nominal location uses its original numeric code, with no row reordering.
    if name == "genbase":
        x = sparse.csr_matrix(x)
    return x, mat[:, d:]


def fingerprint(x, y):
    """Hash matrix values, order and shapes independent of MAT header timestamps."""
    h = sha256()
    for a in (x, y):
        m = sparse.csr_matrix(a, copy=True)
        m.eliminate_zeros()
        m.sum_duplicates()
        m.sort_indices()
        for v, t in (
            (m.shape, "<i8"),
            (m.indptr, "<i8"),
            (m.indices, "<i8"),
            (m.data, "<f8"),
        ):
            h.update(np.asarray(v, dtype=t).tobytes())
    return h.hexdigest()


def verify(name, x, y):
    n, d, labels, pos, k = EXPECTED[name]
    if x.shape != (n, d) or y.shape != (n, labels) or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Wrong dimensions or nonbinary labels in {name}")
    if int(y.sum()) != pos or len(np.unique(y, axis=0)) != k:
        raise ValueError(f"Unexpected label statistics in {name}")
    digest = fingerprint(x, y)
    if digest != MATRICES[name]:
        raise ValueError(
            f"Content mismatch in {name}, got {digest}. Check row/column ordering and values."
        )
    return {
        "name": name,
        "N": n,
        "D": d,
        "L": labels,
        "distinct": k,
        "positives": pos,
        "empty_rows": int((y.sum(1) == 0).sum()),
        "cardinality": pos / n,
        "density": pos / (n * labels),
        "source": BASE + stem(name) + ".rar",
        "archive_sha256": ARCHIVES[name],
        "members": members(name),
        "XY_sha256": digest,
    }


def process(name, args):
    output = args.out / (name + ".mat")
    if args.verify_only or output.exists():
        existing = io.loadmat(output, variable_names=["X", "Y"])
        report = verify(name, existing["X"], existing["Y"])
        if args.verify_only:
            return report
    pairs = [convert(name, part) for part in read_members(name, args)]
    if len(pairs) == 1:
        x, y = pairs[0]
    else:
        x = np.vstack([a for a, _ in pairs])
        y = np.vstack([b for _, b in pairs])
    report = verify(name, x, y)
    if not output.exists():
        args.out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out) as temp:
            path = Path(temp) / output.name
            io.savemat(path, {"X": x, "Y": y}, do_compression=True)
            back = io.loadmat(path)
            verify(name, back["X"], back["Y"])
            path.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--arff-dir", type=Path, help="Flat folder of original decompressed ARFF files"
    )
    inputs.add_argument(
        "--archive-dir", type=Path, help="Flat folder of original MULAN RARs"
    )
    inputs.add_argument(
        "--verify-only",
        action="store_true",
        help="Offline verification of existing MAT files",
    )
    parser.add_argument("--names", choices=EXPECTED, nargs="+", default=list(EXPECTED))
    parser.add_argument(
        "--manifest", type=Path, help="Optional output JSON for statistics and hashes"
    )
    args = parser.parse_args()
    results = []
    for name in args.names:
        result = process(name, args)
        print(json.dumps(result), flush=True)
        results.append(result)
    if args.manifest:
        args.manifest.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
