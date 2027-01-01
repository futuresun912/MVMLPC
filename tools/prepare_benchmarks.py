"""Prepare the 11 matched benchmark tasks and one-based split files.

Use --subset emotions for a quick start, --subset small for all non-image
tasks, or omit --subset for the full set. Reuse verified files on restart.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import check_images
import prepare_data
import prepare_images
import prepare_views
import splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subset', choices=('emotions', 'small', 'all'), default='all')
    parser.add_argument('--splits', type=int, nargs='+', choices=range(1, 6),
                        default=list(range(1, 6)), help='Image PCA partitions to build')
    exclusive = parser.add_mutually_exclusive_group()
    exclusive.add_argument('--input', type=Path, help='Flat source archive folder, no downloads')
    exclusive.add_argument('--verify-only', action='store_true', help='Check prepared files offline')
    args = parser.parse_args()
    data = prepare_images.DATA
    if args.input and not args.input.is_dir():
        parser.error(f'Missing source directory {args.input}')
    single = ['emotions'] if args.subset == 'emotions' else prepare_data.EXPECTED
    for name in single:
        config = argparse.Namespace(out=data, arff_dir=None, archive_dir=args.input,
                                    verify_only=args.verify_only or (data / f'{name}.mat').exists())
        report = prepare_data.process(name, config)
        splits.ensure(report['N'], args.verify_only)
        print(name, report['N'], report['D'], report['L'], report['positives'], flush=True)
    if args.subset == 'emotions':
        return
    for name, info in prepare_views.EXPECTED.items():
        prepare_views.prepare(name, args.input, args.verify_only)
        splits.ensure(info[0], args.verify_only)
    if args.subset == 'small':
        return
    for name, info in prepare_images.SOURCES.items():
        splits.ensure(info[0], args.verify_only)
        requested = sorted(set(args.splits))
        missing = [s for s in requested if not (data / f'{name}_{s}.mat').exists()]
        if missing and not args.verify_only:
            with TemporaryDirectory() as tmp:
                path = prepare_images.acquire(name, args.input or Path(tmp), args.input is None)
                prepare_images.prepare(name, path, missing, data)
        for s in requested:
            rows = list(check_images.check(data, name, s, 80))
            print(name, s, 'views verified', len(rows), flush=True)


if __name__ == '__main__':
    main()
