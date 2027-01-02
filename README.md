# MVMLPC

MATLAB and GNU Octave implementation of **Multi-View Multi-Label Personalized Classification via Generalized Exclusive Sparse Tensor Factorization**, [Knowledge and Information Systems 67, 8023–8057 (2025)](https://doi.org/10.1007/s10115-025-02449-8).

This independent implementation includes single-view MLPC, multi-view MVMLPC, tensor train (TT), tensor ring (TR), CP and the four exclusive penalty settings. The original geometric-median transfer is the default. An optional ridge map predicts individual tensor codes without searching the training set. See [model, extensions and controls](docs/method.md).

The optional [V4 configuration](docs/response.md) adds a nonlinear map for individual codes and increases the image output rank from 10 to 12. On five public datasets, each of the two training budgets exceeded all 60 corresponding Table 6 means. Compared with [V3](docs/adaptive.md), 47/60 means improved at 60% training and 43/60 after an 80% refit. On 25 matched TT splits, median CPU speedups were **1.54× for fitting** and **1.30× for prediction**. The fast solver and frozen predictor can also be used with the earlier code map.

These are [replacement holdouts](docs/data.md). The original splits and matching EmoDB and Yahoo versions remain unavailable. The [controlled experiments](docs/response.md#matched-comparisons) show a mixed contribution from personalization, especially after refitting. See [all comparisons](results/response_comparison.csv) and the [earlier studies](docs/results.md) for the Weber baseline, single-view experiments and additional sparsity diagnostics.

## Start without downloads

From the repository root, run the tests and a small synthetic example. The portable path requires no compiler.

```matlab
run_tests
setup_mvmlpc
run_public('smoke')
```

For faster CPU execution, run `build_mvmlpc` and then `run_tests` again. The optional `build_mv_design` adds a LAPACK solver used when `fastDesign` is enabled. Use a MATLAB-supported C++ compiler or Octave with mkoctfile. Both paths were tested in GNU Octave 9.4. MATLAB R2021a syntax was checked statically. No MATLAB runtime was available.

## Try a real dataset

Install the system libarchive library with RAR support, then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python tools/prepare_benchmarks.py --subset emotions
```

```matlab
% Response-based codes with the frozen predictor, 60/20/20 split
setup_mvmlpc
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
