# MVMLPC

MATLAB and GNU Octave implementation of **Multi-View Multi-Label Personalized Classification via Generalized Exclusive Sparse Tensor Factorization**, [Knowledge and Information Systems 67, 8023–8057 (2025)](https://doi.org/10.1007/s10115-025-02449-8).

This independent implementation includes single-view MLPC, multi-view MVMLPC, tensor train (TT), tensor ring (TR), CP and the four exclusive penalty settings. The original geometric-median transfer is the default. An optional ridge map predicts individual tensor codes without searching the training set. See [model, extensions and controls](docs/method.md).

## Latest results

The [V7 configuration](docs/budget.md) averages thresholds fitted on validation data. Across Emotions, Plant, Scene, Pascal07 and MIRFlickr it exceeded **60 of 60 comparable Table 6 means** at both 60% training and 80% refit. Both budgets use the same 60 targets. Mean macro F1 rose from 0.5369 to 0.5393 and from 0.5469 to 0.5490 relative to [V6](docs/shrink.md). Example AUC is unchanged. Scene declined slightly on average. The [new small-task rotations](docs/budget.md#fresh-rotations-and-sparsity) show little overall difference from V6. See [all comparisons](results/budget_comparison.csv).

- **Prediction.** [Batch inference](docs/budget.md#batch-prediction) achieved a median 1.355× speedup over V6 tiled prediction on 15 models with identical decisions. Scene CP was slower.
- **Training.** The [compact TT option](docs/budget.md#lower-training-budget) gave a median 1.68× speedup over V6 and 38.2% smaller frozen predictors across 25 pairs. Its mean metric value fell by 0.00725 relative to full V7. For TT, TR and CP together, [sharing one feature design](docs/shrink.md#training-three-formats) saved 53.3% of CPU time on five V6 first-split comparisons.
- **Ablations.** [Personalization](docs/budget.md#personalized-and-structural-controls) improved 57 of 60 means over disabling the local term at 60% training. Exclusive regularization increased sparsity. Its predictive effect and that of higher-order interactions varied by format.
- **Sparsity.** Optional [training-code refinement](docs/shrink.md#training-factor-sparsity) produced 79.96% zeros for TT, 87.26% for TR and 95.64% for CP in the five-dataset PRESS studies. It adds training work. The [V7 checks](docs/budget.md#fresh-rotations-and-sparsity) report the three smaller datasets separately.

These are [replacement holdouts](docs/data.md). The original split indices and matching EmoDB and Yahoo versions remain unavailable. The [supplementary experiments](docs/shrink.md#checks-on-other-partitions) report two alternative versions separately. See [V5](docs/press.md), [V4](docs/response.md), [V3](docs/adaptive.md) and [earlier results](docs/results.md) for previous comparisons, the Weber baseline and single-view experiments.

## Start without downloads

From the repository root, run the tests and a small synthetic example. The portable path requires no compiler.

```matlab
run_tests
setup_mvmlpc
run_public('smoke')
```

For faster CPU execution, run `build_mvmlpc`, `build_mv_design`, `build_mv_infer`, `build_mv_sweep` and `build_mv_batch` in order, then repeat `run_tests`. The last build enables batch prediction for dense PRESS models. Use a MATLAB-supported C++ compiler or Octave with mkoctfile. Both paths were tested in GNU Octave 9.4. MATLAB R2021a syntax was checked statically. No MATLAB runtime was available.

## Try a real dataset

Install the system libarchive library with RAR support, then run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python tools/prepare_benchmarks.py --subset emotions
```

```matlab
setup_mvmlpc
% V7, full basis and optional lower training budget
[p7, metrics7, history7] = demo_budget7('emotions',1,'TT',false,false);
[small, values, trace] = demo_budget7('emotions',1,'TT',false,true);
% V6 label calibration and optional accelerated fitting
[p6, metrics6, history6] = demo_shrink('emotions',1,'TT',false);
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

See [data preparation](docs/data.md) for public sources and the [results note](docs/results.md) for scope and limitations. The CSV checks below run offline without datasets. The [V7 reproduction guide](docs/budget.md#reproduction) covers training, paired timing and independent replay. See the [adaptive study](docs/adaptive.md) for raw-score replay, matched controls and pruning.

```sh
python tools/audit.py
python tools/transfer_report.py
python tools/adaptive_report.py
python tools/check_packed.py
python tools/response_report.py
python tools/check_response.py
python tools/press_report.py
python tools/check_press.py
python tools/shrink_report.py
python tools/check_shrink6.py
python tools/check_deployment6.py
python tools/check_fit6.py
python tools/check_formats6.py
python tools/check_sparse6.py
python tools/budget_report.py
python tools/check_budget7.py
python tools/check_calibrate7.py
python tools/check_infer7.py
python tools/check_structure7.py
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
