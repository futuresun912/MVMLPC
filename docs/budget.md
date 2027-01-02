# V7 validation, training cost and prediction

## Which configuration to use

Use the full V7 setting for the five-dataset comparison below. It keeps the [V6](shrink.md) factors, PRESS transfer and gain. A new decision rule averages validation thresholds. For a smaller model there is a separate option with fewer Nyström landmarks and a lower image rank. Both configurations support the same frozen batch predictor. The original geometric-median transfer remains the default of `mvmlpc_train`.

After [preparing Emotions](data.md#first-real-split), run from the repository root.

```matlab
setup_mvmlpc
[p, metrics, history] = demo_budget7('emotions',1,'TT',false,false);
[small, values, trace] = demo_budget7('emotions',1,'TT',false,true);
```

The fourth argument selects the 80% refit, the fifth selects the smaller feature budget and the optional sixth requests sparsification. Use a logical true or false for each switch. The demo returns a frozen predictor. To keep all factors for your own aligned feature matrices, use the training API.

```matlab
setup_mvmlpc
o = struct('format','TT','transfer','ridge','adaptive',true, ...
    'gains',[0 16],'tailCoverage',.5,'responseCodes',true, ...
    'pressCodes',true,'stableCut',true,'ridge',2.^(-4:4), ...
    'maxIter',4,'fastDesign',true,'leanDesign',true, ...
    'fastFit',true,'fastSweep',true);
[m,h] = mvmlpc_train(Xtrain,Ytrain,Xval,Yval,o);
p = mvmlpc_compile(m,true,true);
[scores,H] = mvmlpc_infer(p,Xtest);
```

Each X is a cell array with one numeric matrix per view. Y contains the corresponding binary labels. No test labels enter these calls. Set `stableCut=false` and `labelShrink=true` to recover V6 calibration. Setting both to false recovers the V5 pooled rule. Simultaneous activation is rejected. Use `budget_options(name,split,format,compact)` for all benchmark-specific settings, including image rank. Set `o.sparseCodes=true` before training to reduce training-factor support. Frozen models already discard the training rows of B.

## Threshold selection

For each label with both classes present and nonconstant scores, sort raw validation scores in descending order. At every end of a tie group, compute the precision-weighted F score below. Here k is the number predicted positive, p the number of positive validation labels, and n the number of validation rows.

```math
F_k=\frac{1.8\,TP_k}{k+0.8p},\quad
a_k=\frac{\exp(16\sqrt{p}(F_k-\max_j F_j))}{\sum_i\exp(16\sqrt{p}(F_i-\max_j F_j))}.
```

Take the weighted average of the corresponding raw score cutoffs and normalize it using the pooled rule's offset and scale. Interpolate from the pooled cutoff to that value with weight `0.6*n/(n+256)`. Invalid or uninformative labels keep their original thresholds. The fallback for rare labels and the rule for empty predictions are unchanged. Continuous scores and ranking AUC are unchanged at full budget.

The [validation analysis](../results/calibration7.csv) compares nine rules on 150 pairs of validation halves. Fit the gain, pooled rule and label adjustment on one half, score on the other, then exchange halves. We explored settings using validation data and retained the same parameters for all tasks. Relative to V6, mean Jaccard, macro F1 and micro F1 changed by +0.000631, +0.001723 and +0.000546. Scene's four-metric average fell by 0.000113. These are development measurements. The main partitions have also been used in prior rounds.

## Full-budget results

Each Table 6 comparison uses five holdouts of the same dataset, tensor format and metric. The 60% fit uses 20% for validation. The 80% refit adds those rows to training after freezing the gain and decision rule. Both use the same test rows and the same set of 60 targets. The table averages the 15 dataset-format means for each metric.

| Metric | V6, 60% | V7, 60% | V6, 80% refit | V7, 80% refit |
|---|---:|---:|---:|---:|
| Jaccard | 0.529756 | 0.530282 | 0.535669 | 0.536533 |
| Example AUC | 0.885890 | 0.885890 | 0.888362 | 0.888362 |
| Macro F1 | 0.536932 | 0.539298 | 0.546906 | 0.549046 |
| Micro F1 | 0.613477 | 0.613948 | 0.620506 | 0.621420 |

| Dataset | Wins / ties / losses vs V6 at 60% | Mean change | Wins / ties / losses vs V6 at 80% | Mean change |
|---|---:|---:|---:|---:|
| Emotions | 3 / 3 / 6 | +0.000206 | 9 / 3 / 0 | +0.001369 |
| Plant | 7 / 3 / 2 | +0.002308 | 7 / 3 / 2 | +0.001955 |
| Scene | 2 / 3 / 7 | −0.000182 | 3 / 3 / 6 | −0.000301 |
| Pascal07 | 7 / 3 / 2 | +0.001122 | 8 / 3 / 1 | +0.001375 |
| MIRFlickr | 9 / 3 / 0 | +0.000751 | 7 / 3 / 2 | +0.000499 |
| All | **28 / 15 / 17** | **+0.000841** | **34 / 15 / 11** | **+0.000980** |

V7 exceeded 60 of 60 available means in each setting, by at least 0.010062 and 0.052382 respectively. The two studies share test observations and are not independent replications. The [comparison file](../results/budget_comparison.csv) also gives the sample standard deviation of differences across the five paired splits. Counts use a 1e−12 tie tolerance. The numbers are descriptive.

The [replacement splits and image preprocessing](data.md#source-archives) differ from the original experiments. We use the [repository's metric conventions](method.md#metrics-and-scope). The available EMO-DB and Yahoo versions differ from the target tasks. Their 24 entries remain unverified. The extended estimator, compact transforms and new thresholds should be identified explicitly when reporting results.

## Personalized and structural controls

Each [control](../results/budget_fits.csv) gets its own V7 validation thresholds. We also fit its gain on validation data when the local term is present. The table shows the number of means improved out of 60 and the mean difference across all 60, including losses. There were no ties against these controls.

| Full V7 compared with | Wins at 60% | Mean change | Wins at 80% | Mean change |
|---|---:|---:|---:|---:|
| Local term disabled | 57 | +0.005748 | 56 | +0.005186 |
| One mean code for every query | 57 | +0.005817 | 56 | +0.005425 |
| Separately trained global model | 58 | +0.005668 | 57 | +0.005522 |
| Same transfer features without the PRESS correction | 48 | +0.003026 | 39 | +0.002866 |
| V4 response transfer | 55 | +0.004084 | 52 | +0.004655 |
| Warm initializer | 54 | +0.004101 | 54 | +0.003715 |

Both removing individual codes and giving every query the same code usually reduced performance. The benefit of the [leave-one-out correction](press.md) was less consistent, especially after refitting.

The [structural experiment](../results/structure7.csv) keeps V6 calibration throughout to isolate the effects of the penalty and the interaction paths. It covers all 75 pairs at 60% training. Each pair starts at identical dense factors and uses the same solver budget. The squared Frobenius regularizer matches the initial exclusive cost separately for the view cores and for the label and individual factors together. This matches initial cost only. Neither regularizer is separately optimized by a new parameter search.

| Exclusive model compared with | Wins / ties / losses | Mean change | TT | TR | CP |
|---|---:|---:|---:|---:|---:|
| Squared Frobenius penalty | 29 / 1 / 30 | −0.000612 | −0.001364 | +0.000230 | −0.000702 |
| Additive readout, same gain | 40 / 6 / 14 | +0.000076 | −0.000059 | −0.000028 | +0.000315 |
| Additive readout, gain fitted again | 39 / 5 / 16 | +0.000101 | +0.000064 | −0.000109 | +0.000347 |

Exclusive regularization produced 12.02%, 15.80% and 81.35% exact zeros across TT, TR and CP training factors respectively, before optional refinement. The matched Frobenius fits had no zeros. All 119,135 pooled rows per format remained active in both arms. The evidence supports within-row sparsity. Predictive gains from this penalty were mixed.

The additive readout discards terms with two or more nonconstant views while keeping the fitted factors and predicted individual code. The code can still depend on all views. Both gain policies recalibrate thresholds. We cross-check the reduced contraction against a sum of single-view evaluations with the intercept counted once. The small average advantage of the full contraction with re-estimated additive gain ranges from +0.000012 to +0.000164 when omitting one dataset at a time. TR has a negative mean difference. This comparison isolates the final readout and gives limited evidence for a general benefit from higher-order terms.

## Fresh rotations and sparsity

Two [additional five-fold rotations](../results/budget_folds.csv) with seeds 912501 and 912502 use Emotions, Plant and Scene. In each rotation, three folds train, one calibrates and one tests, with every row serving once for validation and once for testing. We fitted 90 models with the full basis. The ten observations per dataset, format and metric are averaged before comparison.

| V7 compared with | Wins / ties / losses | Mean change |
|---|---:|---:|
| V6 calibration | 15 / 9 / 12 | +0.000037 |
| V5 pooled calibration | 19 / 9 / 8 | +0.000469 |
| Local term disabled with fresh V7 calibration | 30 / 0 / 6 | +0.006544 |

Compared with V6, the mean changes on Emotions, Plant and Scene were +0.000689, −0.000676 and +0.000098. Macro F1 increased by 0.000402 on average while Jaccard and micro F1 fell by 0.000227 and 0.000026. These rotations show small and mixed changes from calibration. The personalization result is more consistent across these tasks.

The optional [training-code refinement](shrink.md#training-factor-sparsity) lowered the original objective on all 90 fits. All previously active rows remained active. Test scores and decisions were unchanged. We pool entries across all A, B and C factors within each format. The dataset mixture differs from the older five-task sparsity table, which includes many more individual rows from the two image tasks.

| Format | Zeros before | Zeros after | Pairs with lower objective |
|---|---:|---:|---:|
| TT | 32.30% | 49.36% | 30/30 |
| TR | 54.01% | 65.97% | 30/30 |
| CP | 82.96% | 83.39% | 30/30 |

These fractions concern training factors. They do not imply the same fraction of zero entries in the reconstructed coefficient tensor or recovery of a particular latent basis.

## Efficiency

### Lower training budget

`landmarkLimit` caps the number of landmarks per dense view. Sample the full deterministic set first and use a prefix, so changing the cap does not change the random draws of subsequent views. The compact configuration uses a cap of 256 instead of 512 on non-image tasks and 48 instead of 96 on image tasks. For images it also reduces the output subspace from 12 to 10 directions. The solver iteration budget, PRESS regularizer grid and validation policy stay fixed relative to full V7.

`fastPress` reuses projected tensor cores for the shared and individual validation readouts. For a tall primal design A with at least three rows per column, it can use an upper Cholesky factor R of the regularized feature Gram matrix. Each leverage is the intercept term 1/n plus the squared norm of a row of A/R. The solve uses at most 1,024 rows per block. Dual problems, weak regularization and unsuccessful factorizations use the eigenvector calculation. This changes arithmetic order and may affect roundoff. The [numerical test](../tests/test_budget7.m) checks the result against a direct solve including collinear features. The timing comparison measures the whole configuration.

The [paired CPU study](../results/budget_cpu.csv) compares V6 TT with compact V7 TT on the same 60% training split for each pair. Each arm runs once per split, alternating the order across splits. Timings cover feature construction from in-memory views, training, validation and freezing. They exclude disk access, external image PCA, test scoring and equivalence checks. We request validation metrics in both arms. Training calls that return only the model can now skip the final metric calculation. Frozen sizes use Octave's `whos` and exclude external PCA storage.

| Dataset | Pairs faster | Median CPU speedup | Median reduction in frozen bytes |
|---|---:|---:|---:|
| Emotions | 3 / 5 | 1.25× | 22.4% |
| Plant | 5 / 5 | 2.14× | 29.3% |
| Scene | 5 / 5 | 2.98× | 38.2% |
| Pascal07 | 5 / 5 | 1.68× | 41.1% |
| MIRFlickr | 5 / 5 | 1.35× | 41.0% |
| **All 25 pairs** | **23 / 25** | **1.68×** | **38.2%** |

Total CPU time was 216.02 s for V6 and 114.69 s for compact V7. A slow MIRFlickr split 3 measurement (57.60 s vs 18.88 s) strongly influences the total on this shared host. The paired median is more representative. These figures apply only to TT and include the basis reduction.

Compact TT exceeded all 20 available TT targets, with a minimum margin of 0.03659. Its mean across the 20 entries fell by 0.005865 versus V6 (4 wins, 16 losses) and 0.007255 versus full V7 (2 wins, 18 losses). The largest loss versus V6 was Pascal07 Jaccard, down 0.02577. Choose full V7 when accuracy takes priority. For acceleration with unchanged decisions in this study, use batch prediction on the full model.

### Batch prediction

The optional batch extension tiles both view transforms and PRESS code prediction in blocks of up to 256 rows. On compatible x86-64 GNU/Linux builds with AVX2 it uses vector exponentials. Other builds use scalar exponentials. A frozen model remains usable when the extension is absent. Use `mvmlpc_infer(p,Q,true)` for the reference projection near exact ties, or `mvmlpc_compile(m,true)` to keep the V6 tiled path.

The [prediction comparisons](../results/infer7.csv) used the first 60% split of each dataset, all three formats and the same V6 model in each pair to isolate the execution change. They time the numeric query views through binary decisions after warm-up. There are six alternating pairs per model, 90 total. We took the median per method first, then the ratio. Across 15 models the median ratio was 1.355×. Fourteen improved and Scene CP ran at 0.954×. Summed median CPU seconds per batch fell from 0.9633 to 0.7348. The largest absolute score difference was 4.05e−14 or less, no binary decision changed, and strict-mode outputs were identical. Measurements used one BLAS thread with GNU Octave 9.4 on a shared host. They are workload-specific.

## Reproduction

Run these optional builds in order before the native benchmarks. `build_mv_batch(true)` selects scalar exponentials even on supported vector hardware. Without builds, the demos and tests use the portable implementations.

```matlab
setup_mvmlpc
build_mvmlpc
build_mv_design
build_mv_infer
build_mv_sweep
build_mv_batch
run_tests
```

Prepare the [five public tasks](data.md). Use a separate checkout when regenerating files. Rebuild score caches after changing any data, partition, solver or training option. Reusing the V4 and V5 component predictions here is valid because full V7 only changes the decision rule. Octave recomputes the V7 gain and rule for 75 splits and formats, then evaluates both budgets. Python independently recomputes all arms using the validation rows. The raw comparison covers 150 model evaluations and 900 controls.

```matlab
setup_mvmlpc
run_response('response_runs')
run_press('press_runs')
pilot_calibrate7('results/calibration7.csv','press_runs')
replay_budget7('results/budget_replay.csv','press_runs')
check_budget_folds('results/budget_folds.csv')
check_structure7('results/structure7.csv')
bench_infer7('results/infer7.csv')
bench_budget7('results/budget_cpu.csv',{'mirflickr','pascal07','scene','plant','emotions'})
```

```sh
python tools/budget_report.py --press press_runs --response response_runs --output checked
```

Run these checks offline on the archived CSV files. They require the Python packages in `requirements.txt`.

```sh
python tools/budget_report.py
python tools/check_budget7.py
python tools/check_calibrate7.py
python tools/check_infer7.py
python tools/check_structure7.py
```
