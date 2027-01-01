# Run the public benchmarks

Run the following commands from the repository root. The scripts read public research datasets under their original usage terms. No dataset, split or compiled binary is required to exercise the three solvers on synthetic inputs.

```matlab
setup_mvmlpc
run_public('smoke')
```

## First real split

Use Python with NumPy, SciPy and libarchive-c. RAR readers also need the system libarchive shared library with RAR support. Python 3.12 and GNU Octave 9.4 were used for verification.

```sh
python -m pip install -r requirements.txt
python tools/prepare_benchmarks.py --subset emotions
```

```matlab
setup_mvmlpc
run_public('emotions',1,'spot')
```

This creates 12 fit records for Emotions under the single-view and two-view settings. The first split is a smoke test. Use five holdouts to compare means.

## All matched tasks

```sh
python tools/prepare_benchmarks.py
python tools/prepare_benchmarks.py --verify-only
```

```matlab
setup_mvmlpc
run_public
```

The full run covers six single-view and five multi-view tasks with five holdouts. It produces 345 fit records in `rerun/`, including controls. No EmoDB or Yahoo download is required. Neither available supplementary version matches the journal dimensions. Run `python tools/audit.py --matched --raw rerun --output checked` to require exactly 345 fits and the 245 paired interventions for the public tasks.

- For nine tasks without image PCA, prepare with `--subset small` and execute `run_public('small')`.
- For one partition per task, prepare with `--splits 1` and execute `run_public('all',1,'spot_all')`. Split files still contain all five permutations. Only the requested image partitions are built.
- To avoid downloading, pass `--input DIR` with the original files listed below in one directory. Existing prepared data are checked before reuse. The `--verify-only` option checks previously prepared data and permutations offline.
- The scripts write to `data/` and `reference/`. A conflicting split file is rejected. Move a stale cache aside before rebuilding. Use a new output directory after changing the solver, options or data, since the MATLAB runner skips completed arms.

## Source archives

| Provider | Local filenames for `--input` |
|---|---|
| [MULAN](https://sourceforge.net/projects/mulan/files/datasets/) | `birds.rar`, `emotions.rar`, `genbase.rar`, `medical.rar`, `rcv1subset2.rar`, `yeast.rar`, `scene.rar` |
| [PlantPseAAC](https://www.uco.es/grupos/kdis/MLLResources/ucobigfiles/Datasets/Full/PlantPseAAC_Mulan.zip) | Save as `plant.zip` |
| [IMVML-Benchmark release](https://github.com/RowanLi/IMVML-Benchmark/releases/tag/datasets-v1.0) | `pascal07_six_view.mat`, `mirflickr_six_view.mat` |

Source SHA-256 values are pinned in the readers. Prepared non-image matrices are verified by hashes over shapes, indices and values. Birds combines the original training and test files before resplitting, including 294 rows with no positive label. The unique Genbase identifier column is zeroed. Emotions uses consecutive feature blocks of 64 and 8, Plant uses 20, 20 and 400, and Scene uses 147 and 147. Public Yeast has label cardinality 4.237, differing from 4.327 in the journal.

Each permutation uses NumPy seed 272001 through 272005. The first 60% of rows train, the next 20% calibrate and the final 20% test. Holdouts can overlap. These are reproducible replacements for unavailable original split indices.

Image features come in six aligned views. Pascal07 lists two views in the journal, alongside six feature widths. We use all six published descriptors. Histograms are normalized by their row total and square-rooted, leaving empty histograms at zero. Gist is used directly. PCA is fit only on training rows for each split. The cache stores at most 128 components per view and the compact pipeline uses up to 80. This cap can retain less than 90% of training variance. Inspect the measured fractions with `python tools/check_images.py --prefix 80`. Checks include label order, split identities, orthonormality and training centering. The two image tasks require more memory, storage and preprocessing time than the small subset.
