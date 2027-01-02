# Adaptive calibration and streamed inference

The V3 configuration is optional. It keeps the TT, TR and CP objectives and changes the initialization, iteration budget, transfer gain and decision rule. The default API still uses Weber transfer. The [V2 ridge experiments](results.md) are unchanged.

## Reproduce the measurements

Prepare the [public datasets](data.md). For a single Emotions run, only that dataset is required.

```matlab
setup_mvmlpc
% Optional CPU extensions, including the two prediction kernels
build_mvmlpc
run_tests
[p, metrics] = demo_transfer('emotions',1,'TT',false,true);
[p80, metrics80] = demo_transfer('emotions',1,'TT',true,true);
```

For custom data, use aligned cell arrays of views and binary label matrices. For image descriptors, apply the external split-specific image projection first. Keep test labels separate from calibration and pruning.

```matlab
setup_mvmlpc
o = struct('format','TT','transfer','ridge','maxIter',4, ...
    'ridge',2.^(-4:4),'gains',[0 16],'adaptive',true,'tailCoverage',.5);
m = mvmlpc_train(Xtrain,Ytrain,Xval,Yval,o);
p = mvmlpc_pack(m);
[S,H] = mvmlpc_predict_fast(p,Xtest);
% Optional pruning on the original validation set, before any refit
[small,info] = mvmlpc_prune(p,Xval,Yval);
```

Use a new output directory after modifying the algorithm, data or split definitions. Matching cached jobs are reused. The following commands rebuild the experiments and independently verify the scores.

```matlab
setup_mvmlpc
run_adaptive('adaptive_runs')
check_rare('rare_holdouts.csv')
bench_adaptive('adaptive_cpu.csv')
bench_predict_fast('predict_fast.csv')
bench_pruning('pruning_v3.csv')
bench_pruning('pruning_adaptive.csv',[],[],@adaptive_options)
```

```sh
python tools/adaptive_report.py --raw adaptive_runs --output checked
python tools/adaptive_report.py
python tools/check_packed.py
```

The first command reads the local MAT profiles and generates new tables in `checked/`. The other two verify the shipped CSVs offline. The raw audit reconstructs gain, margins, quantiles, predictions and metrics, including the frozen 80% refit rule. It checks the recorded objectives and split identities. It does not reimplement model optimization in Python.

## Table 6 coverage

Each comparison uses the unrounded mean of five seeded test results for one dataset, tensor format and metric. The primary metrics are example Jaccard accuracy, example AUC, macro F1 and micro F1. Constant-label examples contribute zero to example AUC. The [per-split CSV](../results/adaptive_fits.csv) also gives valid-example AUC, label AUC, score MSE and results without the rare-label supplement. See the [means and sample standard deviations](../results/adaptive_summary.csv) and [all comparisons](../results/adaptive_comparison.csv).

| Training budget | At or above paper | Better / tied / worse than V2 | Mean change from V2 | Smallest margin above paper |
|---|---:|---:|---:|---:|
| 60% | 60/60 | 54 / 0 / 6 | +0.010986 | +0.005225 |
| 80% refit | 60/60 | 53 / 1 / 6 | +0.012314 | +0.034342 |

The following changes average the three tensor formats and four metrics equally. They describe the complete configurations. These averages are descriptive and are not an additional paper metric.

| Dataset | Change at 60% | Change after refit |
|---|---:|---:|
| Emotions | +0.006211 | +0.006144 |
| Plant | +0.001953 | +0.010051 |
| Scene | +0.007339 | +0.002050 |
| Pascal07 | +0.021038 | +0.025039 |
| MIRFlickr | +0.018390 | +0.018283 |

At 60%, Pascal07 TT macro F1 moved from 0.34562 to 0.39758 and MIRFlickr TT from 0.38146 to 0.42836. Plant TT and TR lost accuracy, macro F1 and micro F1 against V2. Plant TR macro F1 was 0.25823 ± 0.02062 against a paper mean of 0.253. The difference is smaller than the split variability.

These are retrospective comparisons. The five holdouts overlap, use replacement split indices and reuse the same test rows across the two budgets. The rare-label change was developed after inspecting the first Plant result. No per-split test labels are passed into model fitting, rule selection or pruning. The test samples are not a new independent cohort. Different preprocessing, truncated image PCA and the unverified EmoDB and Yahoo variants limit replication. Their 24 Table 6 cells remain untested. The single-view and penalty tables were not rerun with this configuration.

## What changed

1. Training-only generalized cross-validation chooses ridge strength from powers of two between 1/16 and 16. The image configuration computes ten output directions on fitted scores divided by the square root of label variance plus 0.01, then restores label units. The optimization budget is two sweeps on images and four elsewhere. This short budget provides no convergence guarantee.
2. For a joint fit, the adaptive option interprets the smallest and largest entries of `gains` as bounds. It projects the validation residual onto the transferred local scores in least squares and clips the scalar to [0, 16]. Zero local energy selects the lower bound. Of 75 main fits, 17 chose zero and 15 hit the upper bound.
3. The adaptive rule supersedes the older balance switch. It averages 448 candidate signed decision margins with weights proportional to the exponential of ten times the square root of validation size times utility. Utility is the weighted mean of accuracy, macro F1 and micro F1 with weights 1, 3 and 1. A single affine rule implements the average. Continuous scores are retained for AUC.
4. With `tailCoverage=.5`, labels expected to have fewer than 12 validation positives can receive an extra decision at the validation score quantile corresponding to half their training prevalence. The cutoff is skipped if its rank is zero or a tie crosses the boundary. The rule preserves the original fallback label. It never computes a quantile on the test batch. Set `tailCoverage=0` to disable this supplement.

### Rare-label sensitivity

After inspecting initial Plant results, we compared the pooled rule with and without the supplement on [two additional five-fold rotations](../results/rare_holdouts.csv). Each rotation uses three folds to train, one to validate and one to test. Each Plant sample is tested once per rotation. The 30 comparisons share data and cover all three tensor formats.

| Configuration | Accuracy | AUC | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|
| V2 | 0.34244 | 0.79675 | 0.26366 | 0.39223 |
| V3 pooled only | 0.35045 | 0.81420 | 0.24994 | 0.38552 |
| V3 with supplement | 0.34769 | 0.81420 | 0.26114 | 0.38409 |

The supplement recovered 0.01120 macro F1 on average, with 15 wins, 14 ties and one loss. Accuracy and micro F1 decreased slightly. Both F1 measures remain below V2 on these rotations.

## Personalization controls

Each entry counts wins / ties / losses over five datasets and four metrics. The number in parentheses is the unweighted mean difference against a separately trained global model of the same tensor format. The local-off controls either recalibrate the decision rule on the validation set or keep the joint rule frozen. The warm control uses the ridge initializer before random perturbation or tensor optimization, with its own validation rule.

| Budget and format | Retrained global | Local off, recalibrated | Local off, frozen | Warm only |
|---|---:|---:|---:|---:|
| 60% TT | 6/0/14 (−0.000715) | 11/0/9 | 6/0/14 | 4/0/16 |
| 60% TR | 11/0/9 (−0.000520) | 13/1/6 | 12/1/7 | 2/0/18 |
| 60% CP | 14/0/6 (+0.001466) | 11/1/8 | 15/0/5 | 11/0/9 |
| 80% TT | 7/0/13 (−0.000823) | 5/0/15 | 7/0/13 | 6/0/14 |
| 80% TR | 10/0/10 (−0.000641) | 10/0/10 | 8/0/12 | 6/0/14 |
| 80% CP | 12/0/8 (+0.000520) | 9/0/11 | 4/0/16 | 11/0/9 |

The clearest local contribution is for CP at 60%. Even there, mean performance against the warm control was slightly lower (−0.000408). The CP frozen-rule comparison reverses after refit. TT and TR have negative mean differences against their retrained global counterparts at both budgets. This evidence supports a configuration-dependent benefit. It does not establish universal gains from local codes, tensor refinement or a particular factorization.

## Speed and sparsity

GNU Octave 9.4 with single-threaded OpenBLAS and compiled kernels. MATLAB R2021a compatibility was checked by static analysis only. Timings are CPU seconds, excluding downloads, loading, image PCA and compilation.

- [Paired V2 and V3 training and inference](../results/adaptive_cpu.csv) cover all 25 TT splits at 60%. Fitting includes feature preparation, calibration and packing. The median V2/V3 ratios were 1.069× for fitting and 1.087× for a test batch. V3 was faster on 20 and 22 splits respectively. Summed fit times were 46.62 and 44.75 seconds. Prediction uses the median of four warmed alternating pairs per split. The larger image rank increases model size.
- [Same-model inference](../results/predict_fast.csv) compares the streamed readout to the previous readout on split 1. Across 30 pairs per transfer method, the median ratios were 1.089× for ridge and 1.191× for Weber. Plant ridge was slightly slower. Scores and decisions matched exactly in these 60 pairs. The named tensor projection and boundary arrays require 47–82% less peak payload by shape. This excludes other arrays and runtime overhead. No process memory reduction of that size was measured.
- [Adaptive pruning](../results/pruning_adaptive.csv) reduced packed TT factor nonzeros from 137,623 to 98,852 across the 25 fits. Validation rejected every nontrivial candidate on three splits. The remaining fits account for the 28.17% reduction. No test decisions changed. Example AUC improved by 0.00000064 on one split, while auxiliary label AUC fell on eight. [Applying the same procedure to V2](../results/pruning_v3.csv) changed three test decisions.

Pruning ranks entries by a bound on the effect of removing a single coefficient and checks complete candidate masks on validation data. It preserves a representative of each active row. Reported counts cover the packed tensor factors only, excluding feature maps, code regression and discarded per-training-row codes. Dense storage and kernels remain in use. Pruning has no clear timing benefit. This is a deployment option separate from the training-time exclusive penalty and the [original factor sparsity diagnostics](results.md#sparsity-and-iteration-budgets).
