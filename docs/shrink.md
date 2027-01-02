# V6 calibration and training

V6 adds a validation-fitted decision threshold for each label, optional accelerated training and individual-code sparsification for tensor ring (TR) and CP. It keeps the [V5 PRESS transfer](press.md), tensor ranks, initialization, exclusive penalties and solver budget. The original geometric-median estimator remains the default. The V6 configuration is an extension of the paper.

## Usage

Follow the [data instructions](data.md) for Emotions, then run these commands in the repository root. The compiler steps are optional for training and prediction.

```matlab
setup_mvmlpc
% Optional CPU kernels
build_mvmlpc
build_mv_design
build_mv_infer
build_mv_sweep
run_tests

[p, metrics, history] = demo_shrink('emotions',1,'TT',false);
[cp, values, trace] = demo_shrink('emotions',1,'CP',true,true);
disp(trace.sparsification)
```

The fourth argument selects the 80% refit. The last argument enables training-factor sparsification. The demo returns a frozen predictor. To keep the full factors or train all three formats on aligned numeric views, use the following example. Xtrain, Xval and Xtest are cell arrays with one matrix per view. Use binary label matrices with the same row order as their views.

```matlab
setup_mvmlpc
o = struct('transfer','ridge','adaptive',true,'gains',[0 16], ...
    'tailCoverage',.5,'responseCodes',true,'pressCodes',true, ...
    'ridge',2.^(-4:4),'maxIter',4,'labelShrink',true, ...
    'fastDesign',true,'leanDesign',true,'fastFit',true,'fastSweep',true);
[models,history] = mvmlpc_train_formats(Xtrain,Ytrain,Xval,Yval,o,false);
p = mvmlpc_compile(models.TR,true);
[S,H] = mvmlpc_infer(p,Xtest);
```

The three-format API constructs one training design per phase. Each format still learns its own factors, gain and thresholds. Setting the last argument to true freezes the initial validation rules before the combined development-set refit. To train only one model, set `o.format` and call `mvmlpc_train` or `mvmlpc_refit` directly. Use `shrink_options` for the public studies, including the image-specific rank and mode. The single-format and shared-design APIs are compared in [test_design6](../tests/test_design6.m).

## Threshold selection

First fit V5's bounded local gain and pooled threshold on validation data. For label j, sort the validation scores in descending order and evaluate F1 only at the ends of tie groups. Choose the highest threshold among equal optima. Express that score in the same normalized units as the pooled threshold. Let n be the number of calibration rows.

```math
w=\frac{n}{2(n+256)},\qquad
t_j=(1-w)t_{\mathrm{pool}}+w t_j^{\mathrm{F1}}.
```

If a column has no positives, no negatives or a constant score, retain the pooled threshold. Keep the rare-label fallback and forced first prediction unchanged. This adjustment changes binary predictions only. Scores and ranking metrics are unchanged for fixed factors. To use the V5 rule with the new solver, set `o.labelShrink=false`.

[Within-validation results](../results/shrink6_validation.csv) cover nine rules and 150 calibration and evaluation half-pairs. On each development split the gain and rule were fit on the odd validation rows and scored on the even ones, then the halves were reversed. We chose a smooth sample-size weight to reduce reliance on small validation sets. Its mean change over the pooled cut was +0.003404 across four metrics. The capped linear candidate had a slightly larger validation average. We kept the smooth rule across datasets, formats and budgets. The evaluation below is retrospective. These datasets and the main partitions were used in earlier development rounds.

## Matched results

A comparison is one mean of five holdouts for one dataset, format and metric. Both budgets share the same test observations and the same 60 paper targets. All four metrics are maximized. Dataset and format means have equal weight. The 80% refit reuses validation rows for training only after freezing the 60% model's calibration.

| Metric | V5, 60% | V6, 60% | V5, 80% refit | V6, 80% refit |
|---|---:|---:|---:|---:|
| Jaccard | 0.528244 | 0.529756 | 0.534308 | 0.535669 |
| Example AUC | 0.885890 | 0.885890 | 0.888362 | 0.888362 |
| Macro F1 | 0.528542 | 0.536932 | 0.538826 | 0.546906 |
| Micro F1 | 0.611016 | 0.613477 | 0.617999 | 0.620506 |

| Dataset | Wins / ties / losses vs V5 at 60% | Mean change | Wins / ties / losses vs V5 at 80% | Mean change |
|---|---:|---:|---:|---:|
| Emotions | 0 / 3 / 9 | −0.001528 | 2 / 3 / 7 | −0.001257 |
| Plant | 2 / 3 / 7 | −0.000684 | 8 / 3 / 1 | +0.002135 |
| Scene | 9 / 3 / 0 | +0.001147 | 4 / 4 / 4 | −0.000056 |
| Pascal07 | 9 / 3 / 0 | +0.010494 | 9 / 3 / 0 | +0.009099 |
| MIRFlickr | 9 / 3 / 0 | +0.006025 | 9 / 3 / 0 | +0.005013 |
| All | **29 / 15 / 16** | **+0.003091** | **32 / 16 / 12** | **+0.002987** |

V6 exceeded all 60 available Table 6 means in each budget. The smallest margins were +0.005151 for Plant CP macro F1 and +0.049470 for Emotions TR macro F1, respectively. The largest declines from V5 were Emotions CP Jaccard (−0.004062) and Emotions TR Jaccard (−0.003922). These are [replacement holdouts](data.md), with capped external PCA on image data. The two unmatched EmoDB and Yahoo versions account for 24 unverified targets. See [metric definitions](method.md#metrics-and-scope) for undefined cases.

## How much do individual codes contribute?

Every control in the following table uses its own V6 calibration. The comparison with V5 above holds the transfer fixed and changes only the calibration rule. The controls below hold the calibration method fixed and change the model. Counts use a 1e−12 tie tolerance. All counts and differences are descriptive.

| V6 relative to | 60% wins | Mean change | 80% wins | Mean change |
|---|---:|---:|---:|---:|
| Local term disabled and recalibrated | 58/60 | +0.005303 | 54/60 | +0.004684 |
| Separately trained global model | 55/60 | +0.005012 | 58/60 | +0.005350 |
| Mean individual code | 56/60 | +0.005145 | 55/60 | +0.004825 |
| Initializer alone | 52/60 | +0.002876 | 49/60 | +0.003555 |
| Same basis without PRESS correction | 49/60 | +0.002500 | 44/60 | +0.002670 |
| V4 response transfer | 55/60 | +0.003697 | 51/60 | +0.004171 |

The comparisons favor personalized transfer on these partitions. The individual terms are disabled after joint training in the first row. The global control is trained separately. This study does not isolate the exclusive penalty or the high-order paths. The [V5 matched experiments](press.md#exclusive-regularization-and-high-order-interactions) found small average accuracy differences for those two interventions.

### Checks on other partitions

In [two new five-fold rotations](../results/shrink_folds.csv) on Emotions, Plant and Scene (seeds 912401 and 912402), each example served once for testing and once for validation per rotation. The other three folds formed the training set. Averaging the ten held-out values per dataset, format and metric, V6 vs V5 gave 15 wins, 9 ties and 12 losses. The mean change was +0.000043, with changes of −0.000732, −0.000879 and +0.001741 respectively. With personalization enabled, V6 improved 29 of 36 means over the recalibrated model without the local term (+0.004811 on average).

We also ran the [supplementary five-fold study](../results/shrink_external.csv) on 535 EMO-DB recordings with speaker-disjoint partitions and 8,157 Yahoo8 rows. Using the [same partitions as V5](../results/press_external.csv), V6 had 4 wins, 6 ties and 14 losses (mean −0.000231). It improved 22 of 24 means over disabling the local term (+0.007727). The alternative versions cannot fill the 24 unmatched Table 6 entries. These checks provide more consistent evidence for the local term than for label-specific thresholds. For small validation sets, compare the pooled rule on development data before adopting the extension.

## Training-factor sparsity

Set `sparseCodes=true` for a joint model with response codes and exclusive p=q=2. Individual B rows are reduced after fitting. The refinement preserves the moments needed to recompute the ridge transfer and keeps an active coefficient in each originally active row. For CP, smaller deletions and an extra candidate step in the current sign region can help when there are few expendable coefficients. Every proposed step must still improve the original objective and pass the support and transfer checks. The stored transfer is retained to avoid changing decisions at ties. A rejected refinement keeps the original fit.

| Format | Full factor zeros before | Full factor zeros after | Individual B zeros after | Median objective decrease | Median extra CPU time |
|---|---:|---:|---:|---:|---:|
| [TT, V5 study](../results/sparse5_press.csv) | 12.02% | 79.96% | 88.11% | 3.56% | 8.25% |
| [TR](../results/sparse6.csv) | 15.80% | 87.26% | 92.19% | 3.51% | 11.07% |
| [CP](../results/sparse6.csv) | 81.35% | 95.64% | 96.74% | 0.093% | 10.57% |

Each row pools entries from 25 full PRESS fits at 60% training, including all A, B and C factors. These experiments use V5 calibration to isolate sparsification. All 50 new TR/CP pairs lowered the training objective, kept all 116,825 active individual rows per format and had identical validation and test scores before and after refinement. Training errors fell while the penalty increased. CP already had high sparsity on small tasks. Its gain in objective was modest. The CPU denominator includes feature construction and fitting. These results do not establish exact paper sparsity per factor. Dense storage still allocates the zeros. The frozen model already removes the individual training rows, so this step adds no prediction speedup.

## Efficiency

The `leanDesign` option assembles the centered design one view at a time, defers validation until the compact map is ready and can use the one-exponential Nyström lift. For larger kernels, accelerated whitening applies only when the compact QR pivots all lie in the unchanged linear block. The PCA basis stays fixed. Numerical guards fall back to the reference design for ambiguous GCV minima and unstable subspaces or compact QR factors. Sparse views keep the original design.

The `fastSweep` option reuses accepted view projections across sweeps, screens label-core trials with the exact quadratic remainder and optionally contracts prefixes in batches of 256. The [first-split study](../results/fit6.csv) fixes the V5 design and changes this option alone. On all 15 fits, factors, step sizes, objective traces, scores and labels matched. It reused 99 projections and screened 547 of 952 trials, up from 485. Median speedup was 1.097×, with 9 of 15 faster. Combined CPU time fell from 51.280 to 50.952 seconds. TT alone used more CPU time in this comparison.

### Training three formats

For experiments that require all three formats, [sharing the training design](../results/formats6.csv) reduced CPU time from 105.746 to 49.351 seconds (53.3%). It computes the training projection and the PRESS correction once. The median ratio of separate to shared CPU time was 2.456×. Across all 15 models, the full training histories, calibrated rules, gains, factors, scores and decisions matched separate V6 fits exactly.

| Dataset | Separate V6 fits (CPU s) | Shared V6 design (CPU s) | Ratio |
|---|---:|---:|---:|
| Emotions | 3.629 | 0.766 | 4.737× |
| Plant | 8.984 | 5.129 | 1.752× |
| Scene | 12.237 | 4.937 | 2.479× |
| Pascal07 | 25.174 | 15.831 | 1.590× |
| MIRFlickr | 55.723 | 22.689 | 2.456× |

Each dataset contributes one pair on its first 60% training split. The shared call ran first on Plant and Pascal07. Measurements include design, fitting and calibration. They exclude loading, splitting the data and test predictions. Each CPU time in the CSV is repeated for the three format checks and counted once. These are small-sample measurements on a shared machine. The ratios are specific to training three formats together.

### Single-format training

The [paired TT benchmark](../results/shrink_cpu.csv) covers five splits per dataset at 60% training. It starts with numeric views in memory and ends with a calibrated, packed and frozen predictor. It excludes file loading, external image PCA, kernel builds, optional sparsification and test evaluation. Both configurations use the native kernels available for their version and enable `fastFit`. Each split was measured in both orders with a single BLAS thread on a shared host. We sum the two CPU times per version and split before taking V5/V6. The table reports medians of those ratios and sums of CPU seconds across both passes.

| Dataset | Median V5/V6 | V6 faster | V5 CPU seconds | V6 CPU seconds |
|---|---:|---:|---:|---:|
| Emotions | 1.086× | 4/5 | 10.009 | 8.415 |
| Plant | 1.452× | 4/5 | 46.997 | 33.943 |
| Scene | 1.641× | 5/5 | 66.678 | 40.559 |
| Pascal07 | 1.127× | 4/5 | 69.397 | 65.090 |
| MIRFlickr | 0.819× | 1/5 | 117.612 | 187.513 |
| All | **1.373×** | **18/25** | **310.694** | **335.522** |

Total CPU time rose 8.0%. In particular, MIRFlickr split 5 took 78.678 seconds for V6 and 23.254 for V5 across both passes. The separate passes had median ratios of 1.326× and 1.207×. The timing variability and MIRFlickr slowdown limit any speed claim. For a workload dominated by large images, benchmark `leanDesign` and `fastSweep` separately on the target host. Setting both to false keeps V6 calibration on the V5 training path. The maximum absolute score difference was 6.073e−14. Applying the same rule produced identical decisions, and the estimated frozen predictor sizes were equal.

## Reproduce and audit

Run the optional builds above for native benchmarks. Measurements used Octave 9.4 with one BLAS thread. Use a separate checkout for reruns so the archived tables stay available. First prepare the public splits. The following commands generate the raw control predictions and train V6 independently on both budgets. Existing caches may be reused only when the data and configuration are unchanged.

```matlab
setup_mvmlpc
run_response('response_runs')
run_press('press_runs')
pilot_shrink6('results/shrink6_validation.csv','press_runs')
run_shrink('results/shrink_direct.csv')
check_press_folds('results/shrink_folds.csv',true)
bench_fit6('results/fit6.csv')
bench_formats6('results/formats6.csv')
bench_shrink('results/shrink_cpu.csv')
bench_sparse6('results/sparse6.csv')
```

The supplementary test requires the [separate EMO-DB and Yahoo archives](press.md#reproduce-and-audit). After preparation, run `check_external('results/shrink_external.csv',true)`.

The raw replay estimates gains and thresholds from the earlier validation scores, recomputes decisions under both budgets and compares the four metrics with [150 fresh MATLAB/Octave fits](../results/shrink_direct.csv). This avoids retraining controls whose scores are unchanged. It requires the V4 and V5 score caches. The archived [per-split metrics](../results/shrink_fits.csv), [means](../results/shrink_comparison.csv) and [paired effects](../results/shrink_effects.csv) can also be checked offline.

```sh
python tools/shrink_report.py --press press_runs --response response_runs --output checked
```

The following checks need only the repository and its Python dependencies.

```sh
python tools/shrink_report.py
python tools/check_shrink6.py
python tools/check_deployment6.py
python tools/check_fit6.py
python tools/check_formats6.py
python tools/check_sparse6.py
```
