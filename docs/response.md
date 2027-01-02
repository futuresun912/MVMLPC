# V4 response-based transfer

This optional extension predicts the learned individual tensor codes from nonlinear features of the training-only ridge initializer. It retains the TT, TR and CP objectives and the [V3 calibration rule](adaptive.md). The original Weber and V2/V3 ridge paths remain available.

## Quick start

Follow the [data preparation instructions](data.md). Only Emotions is needed for the first example.

```matlab
setup_mvmlpc
% Optional, from the repository root with a configured C++ compiler
build_mvmlpc
build_mv_design
run_tests
[model, metrics] = demo_response('emotions',1,'TT',false);
[model80, metrics80] = demo_response('emotions',1,'TT',true);
```

For custom aligned views, use the same split for calibration and optional pruning. Keep test labels separate. The standard predictor still accepts models produced before V4.

```matlab
setup_mvmlpc
o = struct('format','TT','transfer','ridge','maxIter',4, ...
    'ridge',2.^(-4:4),'gains',[0 16],'adaptive',true, ...
    'tailCoverage',.5,'responseCodes',true,'fastDesign',true);
m = mvmlpc_train(Xtrain,Ytrain,Xval,Yval,o);
packed = mvmlpc_pack(m);
% Optional, only before refitting on the validation rows
[smaller, masks] = mvmlpc_prune(packed,Xval,Yval);
% Freeze the original packed model, or use smaller to deploy the pruned fit
p = mvmlpc_compile(packed);
[S,H] = mvmlpc_infer(p,Xtest);
[Sstrict,Hstrict] = mvmlpc_infer(p,Xtest,true);
```

Keep the full model if you need to inspect separate global and individual scores. Freezing removes information required by `mvmlpc_apply`, including original feature projection blocks. Use `mvmlpc_infer` on a frozen model. Its strict option uses the two-exponential kernel and is useful for scores near a threshold.

## How the code predictor works

1. For each training sample, sum the contributions of the views in the ridge initializer's shared coordinates. Center the sum and divide by its training root mean square norm. Save those two training statistics. A query's result is independent of the other rows in its batch.
2. With one coordinate per label, concatenate the coordinates, absolute values and squares. With a reduced-rank head, the coordinates can rotate. Use radial features of squared distance to at most 128 training points, sampled deterministically at the midpoint ranks of equal-count bins ordered by radius. The kernel is `exp(-4 * squared_distance)`.
3. Regress the optimized sample rows of factor B on these features. The fitted tensor determines the training targets for this step. Apply the validation-selected gain and decision rule as in V3. The 80% protocol retrains the projection, factors and code map on the combined development set while preserving the 60% model's gain and decision rule.

The image configuration increases the output rank from 10 to 12. The other three tasks keep their V3 rank. A comparison with V3 therefore measures the complete change. The `linearTT`, `linearTR` and `linearCP` controls use exactly the same fitted factors and rank as V4, regress the same sample codes directly on compact views, and calibrate independently. This isolates the change of transfer basis. `noLocal` disables the individual term and recalibrates the rule. `frozen` disables it without recalibration. `global` trains a separate global model and `warm` evaluates the initializer alone.

## Matched comparisons

A comparison is one five-split mean for one dataset, format and metric. There are 5 × 3 × 4 = 60 comparisons per budget. The two budgets refer to the same 60 Table 6 targets. Positive differences favor V4.

| Dataset | Wins vs V3, 60% | Mean change | Wins vs V3, 80% refit | Mean change |
|---|---:|---:|---:|---:|
| Emotions | 6/12 | +0.000008 | 1/12 | −0.002133 |
| Plant | 5/12 | −0.000505 | 6/12 | +0.001403 |
| Scene | 12/12 | +0.003722 | 12/12 | +0.002927 |
| Pascal07 | 12/12 | +0.016108 | 12/12 | +0.015507 |
| MIRFlickr | 12/12 | +0.004098 | 12/12 | +0.004172 |
| All | **47/60** | **+0.004686** | **43/60** | **+0.004375** |

All 60 five-split means exceeded their paper targets under each budget. The smallest margins were +0.003394 and +0.026036 for Plant TR macro F1. Plant TT macro F1 fell from 0.262973 to 0.252919 at 60%, the largest regression against V3. The gain on Pascal07 TR Jaccard was +0.029520 at 60% and +0.031684 after refitting. The mean changes above weight every dataset, format and metric equally and are descriptive.

| V4 relative to | 60% wins / ties / losses | Mean change | 80% wins / ties / losses | Mean change |
|---|---:|---:|---:|---:|
| Same factors, linear map | 38 / 0 / 22 | +0.001066 | 31 / 0 / 29 | +0.000634 |
| Retrained global model | 41 / 0 / 19 | +0.001150 | 30 / 0 / 30 | +0.000291 |
| Local term disabled, recalibrated | 40 / 0 / 20 | +0.001230 | 33 / 0 / 27 | +0.000285 |
| Local term disabled, frozen rule | 41 / 1 / 18 | +0.001037 | 37 / 0 / 23 | +0.001429 |
| Ridge initializer alone | 25 / 1 / 34 | −0.001418 | 25 / 0 / 35 | −0.000801 |

For Pascal07 TT at 60%, macro F1 was 0.397576 with V3, 0.411789 with the new rank and a linear map, and 0.413284 with the nonlinear map. Most of the gain occurred before changing the transfer basis. On MIRFlickr the nonlinear map fell behind the matched linear control by 0.000761 on average at 60%. The initializer remains competitive. These comparisons support a benefit of individual codes in some settings. They do not establish a consistent advantage over simpler models.

These are exploratory comparisons on five public datasets using five overlapping seeded holdouts each. We examined calibration performance on subsets of the validation rows while designing the transfer features. Test labels are excluded from fitting, code regression and calibration, including the choice of the tail rule. The holdouts were used in earlier development rounds. They do not constitute new independent samples. The training budgets share test rows. Use the [data notes](data.md) for replacement partition indices, external image PCA and feature differences. The available EmoDB and Yahoo variants still do not match the paper. Their 24 Table 6 targets are excluded. No new conclusions about single-view scores, exact latent recovery or convergence follow from this study.

See [per-split observations](../results/response_fits.csv), [means and sample deviations](../results/response_summary.csv) and [comparison with Table 6, V3 and matched linear transfer](../results/response_comparison.csv). Each row of the comparison file uses the mean of five holdouts. The [paired differences](../results/response_effects.csv) compute within-split changes first and include split standard deviations and win/tie/loss counts. Differences within 1e−12 count as ties. These counts do not imply statistical significance. Jaccard accuracy, example AUC, macro F1 and micro F1 are maximized. Undefined example AUC contributes zero, as in the earlier studies.

### Exclusive regularization and interactions

The [50 TT fits](../results/response_structure.csv) use the 60% protocol. Within each split both fits start from the same perturbed dense factors. The squared Frobenius control matches the initial exclusive penalty cost separately for A plus B and for all C blocks. Both fits ran four sweeps on the three smaller datasets and two on the image datasets. Each fit calibrates on the same validation rows. All entries below refer to full training factors, including the individual B rows. No deployment masks are applied.

| Dataset | Zeros in A | Zeros in B | Zeros in C across views | Score change vs Frobenius | Score change vs additive |
|---|---:|---:|---:|---:|---:|
| Emotions | 2.86% | 17.21% | 32.91% | +0.000004 | +0.000463 |
| Plant | 28.21% | 45.09% | 43.94% | −0.002394 | +0.000218 |
| Scene | 3.81% | 15.69% | 27.48% | +0.000874 | −0.000021 |
| Pascal07 | 0% | 10.12% | 50.97% | −0.001554 | −0.000077 |
| MIRFlickr | 0% | 3.54% | 25.30% | +0.000093 | −0.000034 |
| All | 4.71% | 6.90% | 38.82% | −0.000596 | +0.000110 |

The zero fractions pool entries. The score changes average the four main metrics with equal dataset weight. Exclusive regularization set 12.02% of all factor entries to zero while keeping all 119,135 rows active. The Frobenius fits had no exact zeros. Across 20 mean comparisons the exclusive fits won 9 and lost 11. This supports within-row sparsity. An accuracy advantage over matched Frobenius regularization and the manuscript's exact sparsity levels remain unverified.

The additive intervention retains the same predicted sample code, gain and trained factors. It keeps the constant path and paths involving one nonconstant view, then calibrates a new decision rule. A two-state contraction carries the constant and first-order contributions in one pass and is checked against explicit view masking on validation examples. The full TT won 13 comparisons, tied 3 and lost 4. The mean improvement was small. The predicted code can itself depend on multiple views, so this comparison measures high-order paths conditional on that code.

### Additional rotations

[Two new five-fold rotations](../results/response_folds.csv) for each smaller dataset test the same 3,978 observations in a different order. Each observation is in the training, validation and test sets three times, once and once per rotation, respectively. The 270 records combine three formats, three transfer settings and ten splits per dataset. The rotations share subjects and the result is descriptive.

| Dataset | Change vs matched linear | Change vs recalibrated local-off |
|---|---:|---:|
| Emotions | −0.001044 | −0.001565 |
| Plant | +0.000656 | +0.000811 |
| Scene | +0.000724 | +0.000610 |
| Equal-weight mean | +0.000112 | −0.000048 |

The response basis won 23 of 36 dataset, format and metric means against matched linear transfer. It won 19 of 36 against the recalibrated local-off control. The mean difference against linear transfer changed sign between rotations. An active individual term is insufficient evidence of better accuracy. Retain the simpler baselines for comparisons.

## Timing and deployment

All CPU measurements used GNU Octave 9.4 with one OpenBLAS thread per process. Concurrent work contributed timing noise. Ratios below are medians of matched comparisons. They exclude file loading, external image PCA and building native extensions. Do not multiply the ratios from separate experiments.

- [Training implementation](../results/speed4.csv) keeps V3 adaptive TT fixed across 25 dataset/split pairs. The optional divide-and-conquer symmetric eigensolver accelerates the training Gram calculation. Kernel training also uses the existing fused radial kernel when present. The median speedup was 1.90× for design and 1.52× for complete fitting through validation. There were 23 faster fits, no decision changes and maximum score drift below 8e−14. The eigensolver uses extra quadratic workspace. Ties and ill-conditioned factorizations can trigger the reference solver.
- [Frozen inference](../results/compiled_cpu.csv) compares the same V3 adaptive TT model before and after freezing on split 1. Six warmed alternating pairs per dataset gave a median speedup of 1.48×. The compiled model removes redundant map weights, caches landmark norms and can skip the local readout for zero gain. The optional native kernel computes one exponential and its fourth power. Maximum score drift was below 1.5e−14 with zero decision changes. The strict path matched all scores in this experiment. Model bytes from `whos` fell by 7.34–20.30% across the five tasks.

### Complete V3 versus V4 configurations

The [paired benchmark](../results/response_cpu.csv) compares packed V3 TT with frozen V4 TT on 25 splits at 60% training. The fit includes calibration, packing and V4 freezing. Prediction includes the full batch, feature transformation and label decisions. Each fit was timed once per split, alternating which version ran first. Each batch time is the median of four alternating calls after warming up both predictors.

| Dataset | Median fit speedup | Median batch speedup | Change in retained bytes |
|---|---:|---:|---:|
| Emotions | 1.44× | 1.62× | −19.61% |
| Plant | 1.63× | 1.35× | −7.24% |
| Scene | 3.77× | 1.31× | −7.29% |
| Pascal07 | 1.39× | 1.25× | +3.06% |
| MIRFlickr | 1.12× | 1.06× | +3.03% |
| All pairs | **1.54×** | **1.30×** | **−5.74%** |

Fitting was faster on 23/25 splits and prediction on 21/25. Total fit CPU time fell from 201.81 to 126.36 s. Summed median batch times fell from 2.384 to 2.013 s. Byte changes compare the sums of model sizes, excluding the external image projection. The two configurations predict differently. Freezing V4 itself changed no decisions on these batches, with maximum score difference 2.05e−14.

### Optional pruning

After calibration, [validation-only masking](../results/response_pruning.csv) reduced the total nonzero count in packed TT factors from 176,834 to 117,234 (−33.70%) out of 286,110 entries. Two test decisions changed. None of the four main metrics decreased across the 25 splits. The auxiliary label-wise AUC decreased on nine splits. The median speed ratio for masked versus original packed prediction was 0.93× using mvmlpc_apply. The matrices remain dense in memory. Pruning is optional and excluded from the main accuracy and speed tables. These counts exclude the map, preprocessing and discarded training codes.

## Reproduce and audit

Use a fresh directory after a change to preprocessing, data, split files, solvers or options. Completed profiles with matching settings are reused. The paper targets and test labels are read only by evaluation code.

```matlab
setup_mvmlpc
run_response('response_runs')
check_response_folds('response_folds.csv')
check_response_structure('response_structure.csv')
bench_speed4('speed4.csv')
bench_compile('compiled_cpu.csv')
bench_response('response_cpu.csv')
bench_pruning('response_pruning.csv',[],[],@response_options)
```

```sh
python tools/response_report.py --raw response_runs --output checked
python tools/response_report.py
python tools/check_response.py
```

The first command recomputes scores, decisions, gains, margins, quantiles and metrics from the local MAT files, and writes separate CSVs to `checked/`. The other commands check the published CSVs offline. The Python replay checks the supplied score components and objectives. It does not independently train the tensor models. Native binaries, raw profiles, training data and test labels are excluded from the repository.
