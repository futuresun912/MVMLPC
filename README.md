# MVMLPC

MATLAB and GNU Octave implementation of **Multi-View Multi-Label Personalized Classification via Generalized Exclusive Sparse Tensor Factorization**, [Knowledge and Information Systems 67, 8023–8057 (2025)](https://doi.org/10.1007/s10115-025-02449-8).

This independent implementation includes single-view MLPC, multi-view MVMLPC, tensor train (TT), tensor ring (TR), CP and the four exclusive penalty settings. The original geometric-median transfer is the default. An optional ridge map predicts individual tensor codes without searching the training set. See [model, extensions and controls](docs/method.md).

The optional [V5 configuration](docs/press.md) uses a leave-one-out ridge correction when learning to predict individual tensor codes. On five public datasets it exceeded all **60 comparable Table 6 means** under each training budget. Relative to [V4](docs/response.md), 44/60 means improved with 60% training and 50/60 after an 80% refit. Pascal07 declined slightly on average. See the [per-metric comparison](results/press_comparison.csv) and [personalization controls](docs/press.md#matched-results).

On 25 matched TT splits, V5 batch prediction was **1.22× to 1.27× faster** by median CPU time across two runs. Total training time varied with run order. Optional [TT sparsification](docs/press.md#sparsity) increased the fraction of zeros in the full training factors from 12.02% to 79.96% without changing predictions on these splits.

These are [replacement holdouts](docs/data.md). The original split indices and matching EmoDB and Yahoo versions remain unavailable. Tests on two [alternative versions](docs/press.md#additional-checks) are reported separately. See the [V4 comparisons](results/response_comparison.csv), [V3 study](docs/adaptive.md) and [earlier results](docs/results.md) for the Weber baseline, single-view experiments and additional controls.

## Start without downloads

From the repository root, run the tests and a small synthetic example. The portable path requires no compiler.

```matlab
run_tests
setup_mvmlpc
run_public('smoke')
```

For faster CPU execution, run `build_mvmlpc`, `build_mv_design` and `build_mv_infer` in order, then repeat `run_tests`. The last two builds add an optional LAPACK solver and tiled BLAS inference. Use a MATLAB-supported C++ compiler or Octave with mkoctfile. Both paths were tested in GNU Octave 9.4. MATLAB R2021a syntax was checked statically. No MATLAB runtime was available.

## Try a real dataset

Install the system libarchive library with RAR support, then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python tools/prepare_benchmarks.py --subset emotions
```

```matlab
setup_mvmlpc
% V5 PRESS transfer with optional TT sparsification, 60/20/20 split
[p5, metrics5, history5] = demo_press('emotions',1,'TT',false,true);
% V4 response-based codes with the frozen predictor
[frozen, metrics4] = demo_response('emotions',1,'TT',false);
% Adaptive ridge, 60% train, 20% validation, 20% test
[model, metrics] = demo_transfer('emotions',1,'TT',false,true);
% Previous ridge configuration
[model, metrics] = demo_transfer('emotions',1,'TT',false);
% Separate 80% development-set refit after freezing validation choices
[model80, metrics80] = demo_transfer('emotions',1,'TT',true);
% Weber transfer with the 80% refit
demo_kais
```

## Use your own aligned views

Each cell contains an n by d numeric view with the same row order. For one view use a single cell. Supply binary n by L labels. Score matrices are continuous. H contains binary decisions.

```matlab
setup_mvmlpc
opts = struct('format','TT','transfer','ridge','balance',true, ...
              'gains',[0 .25 .5 1 2],'seed',41101);
[m,history] = mvmlpc_train(Xtrain,Ytrain,Xval,Yval,opts);
p = mvmlpc_pack(m);
[scores,H] = mvmlpc_apply(p,Xtest);
metrics = mlpc_metrics(Ytest,scores,H);
```

Use `mvmlpc_refit` instead of `mvmlpc_train` only when all labeled development rows may be reused. For raw image descriptors apply `mv_project_images(rawViews,'data/pascal07_1.mat')` with the fitted model's own split. The routine expects the original six descriptors. It does not extract features from photographs.

## Experiments and verification

See [data preparation](docs/data.md) for public sources and the [results note](docs/results.md) for scope and limitations. The CSV checks below run offline without datasets. See the [adaptive study](docs/adaptive.md) for raw-score replay, matched controls and pruning.

```sh
python tools/audit.py
python tools/transfer_report.py
python tools/adaptive_report.py
python tools/check_packed.py
python tools/response_report.py
python tools/check_response.py
python tools/press_report.py
python tools/check_press.py
```

To reproduce both earlier ridge protocols, prepare all public inputs using `python tools/prepare_benchmarks.py`, then run the following. Use new output folders after changing code, data or options. Completed jobs in a folder are reused.

```matlab
setup_mvmlpc
run_transfer('runs')
verify_calibration('runs')
bench_codes('codes.csv')
bench_preparation('preparation.csv',4)
```

```sh
python tools/transfer_report.py --raw runs --output checked
```

For the original Weber study, run `setup_mvmlpc; run_public` and audit with `python tools/audit.py --matched --raw rerun --output checked`. Data files, raw scores and native binaries are excluded from the repository. Source checksums, deterministic holdouts and summary tables are included or generated by the preparation scripts.

## Citation

```bibtex
@article{fei2025mvmlpc,
  title={Multi-View Multi-Label Personalized Classification via Generalized Exclusive Sparse Tensor Factorization},
  author={Fei, Luhuan and Lin, Weijia and Wang, Jiankun and Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  journal={Knowledge and Information Systems},
  volume={67}, number={9}, pages={8023--8057}, year={2025},
  doi={10.1007/s10115-025-02449-8}
}
```
