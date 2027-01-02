# V5 personalized code transfer

The V5 option uses a leave-one-out ridge response to learn the map to individual tensor codes. It keeps the V4 rank, initialization, exclusive penalty, solver budget and validation rule. The default geometric-median model and all previous configurations remain available. This is an extension of the paper's method.

## Run a model

Follow [data preparation](data.md) for Emotions or the full matched set. From the project root run

```matlab
setup_mvmlpc
% Optional compiled paths, in this order
build_mvmlpc
build_mv_design
build_mv_infer
run_tests
[p, metrics, h] = demo_press('emotions',1,'TT',false,true);
[p80, metrics80] = demo_press('emotions',1,'TR',true);
```

The fourth argument enables an 80% refit. The fifth enables optional sparsification for TT. With custom aligned data the following settings fit the same transfer method. Keep the validation rows separate during training.

```matlab
setup_mvmlpc
o = struct('format','TT','transfer','ridge','ridge',2.^(-4:4), ...
    'gains',[0 16],'adaptive',true,'tailCoverage',.5,'maxIter',4, ...
    'responseCodes',true,'pressCodes',true,'sparseCodes',true, ...
    'fastDesign',true,'fastFit',true);
[m,h] = mvmlpc_train(Xtrain,Ytrain,Xval,Yval,o);
disp(h.sparsification)
p = mvmlpc_compile(m,true);
[scores,H] = mvmlpc_infer(p,Xtest);
```

Keep m for the full training factors. Use the returned p only with mvmlpc_infer. A third argument of true to mvmlpc_infer selects the stricter reference projection. Set sparseCodes to false for TR and CP. The full refinement is available for joint TT with response transfer and exclusive p=q=2. The iteration history describes the solver before sparsification. The additional before/after objective and support are in h.sparsification.

## What changed

The V4 code predictor uses responses fitted to the same rows whose B factors it predicts. A training response can depend strongly on that row's label. V5 corrects the ridge coordinate used as input to the code regressor. For centered design X, ridge penalty λ and unpenalized intercept, the diagonal of the smoothing matrix is

```math
h_i=1/n+x_i^\top(X^\top X+\lambda I)^{-1}x_i.
```

For fitted coordinate u and centered target t in the fixed output basis, use

```math
u_i^{(-i)}=u_i-\frac{h_i}{1-h_i}(t_i-u_i).
```

This identity holds with the feature map, penalty and output basis fixed. Those choices and the tensor factors still use the training set as a whole. There is no full-pipeline leave-one-out refit. The implementation reuses the GCV eigenpairs in blocks of up to 1,024 rows. It caps leverage at 0.99 for numerical safety. The tests compare both primal and dual calculations against explicit row deletion, including weighted output projections.

Center and normalize the corrected responses on the training set. Concatenate the coordinates, absolute values, squares and Gaussian features exp(−squared distance) on up to 128 anchors chosen as in [V4](response.md). The response regressor predicts the fitted individual B rows. Query features use the saved normalization and ordinary ridge coordinates. No labels or training-row shifts are required at prediction. The label-dependent correction is confined to the training design.

The matched control called uncorrected refits this same feature family using ordinary training coordinates. The pooled control assigns every query the mean individual code. The off control removes the local term. All controls recalibrate separately. The V4 response and local-off metrics are checked against the earlier per-split records. Comparisons to the separately trained global model and the initializer reuse those V4 records on the identical design.

## Matched results

Both V5 training budgets exceeded all 60 available Table 6 means. The smallest margins were +0.006925 on Plant CP macro F1 at 60% training and +0.045764 on Plant TR macro F1 after refitting. Maximum leverage across the main runs was 0.73624, below the clipping point.

| Dataset | Wins vs V4, 60% | Mean change | Wins vs V4, 80% refit | Mean change |
|---|---:|---:|---:|---:|
| Emotions | 12/12 | +0.008749 | 10/12 | +0.003293 |
| Plant | 10/12 | +0.009071 | 12/12 | +0.011652 |
| Scene | 8/12 | +0.001105 | 12/12 | +0.003402 |
| Pascal07 | 4/12 | −0.000780 | 6/12 | −0.000525 |
| MIRFlickr | 10/12 | +0.001206 | 10/12 | +0.000956 |
| All | **44/60** | **+0.003870** | **50/60** | **+0.003755** |

| V5 compared with | 60% wins | Mean change | 80% wins | Mean change |
|---|---:|---:|---:|---:|
| Same basis family without the PRESS correction | 45/60 | +0.003053 | 46/60 | +0.002956 |
| Mean individual code | 55/60 | +0.005337 | 48/60 | +0.004000 |
| Local term disabled, recalibrated | 56/60 | +0.005100 | 46/60 | +0.004040 |
| Separately trained global model | 53/60 | +0.005020 | 50/60 | +0.004047 |
| Ridge initializer alone | 49/60 | +0.002452 | 50/60 | +0.002955 |

The main comparisons favor individual codes more often than the earlier [V4 study](response.md). Benefits are uneven. Relative to V4, example AUC improved in 15/15 cases at 60% training and 14/15 after refitting. Macro F1 improved in only 8/15 cases at 60%. The largest declines were Scene TT macro F1 (−0.003375) and Emotions CP Jaccard (−0.005882) under the two respective budgets. The comparisons provide evidence for improved transfer on these data. They do not establish a general accuracy advantage of exclusive penalties or high-order paths.

A comparison is one five-holdout mean for one dataset, format and metric. All four metrics are maximized. Results are descriptive. The twenty percent test rows are the same under both budgets. The 80% refit freezes calibration from the 60% fit before reusing validation rows. Every model has its own calibration without access to test labels. We used subsets of the validation splits to compare candidate feature maps, then fixed one configuration across datasets and formats. The main test sets overlap and were evaluated in earlier development rounds. See [protocol and metrics](method.md) for undefined AUC, replacement indices and data limitations. Image features use capped, externally fitted PCA. The two unmatched datasets account for 24 further Table 6 targets. Earlier single-view and regularizer experiments are separate.

[Per-split metrics](../results/press_fits.csv) cover 25 splits, three formats, five predictions and two training budgets. [Mean comparisons](../results/press_comparison.csv) include the paper means, across-split sample deviations and all control means. [Paired effects](../results/press_effects.csv) include within-split differences and sample deviations. Counts in this report compare means with a tie tolerance of 1e−12 for controls. Paper margins use unrounded means.

## Exclusive regularization and high-order interactions

We repeated the [V4 TT controls](response.md#exclusive-regularization-and-interactions) with the V5 transfer on all 25 splits at 60% training. In each pair both fits started at the same dense factors. The squared Frobenius penalty matched the initial exclusive cost separately for A plus B and for the C blocks. Each fit used its own validation calibration. The additive comparison kept the predicted individual code and gain, removed paths involving two or more nonconstant views and recalibrated thresholds. It measures interactions conditional on a code that can already depend on multiple views.

| Full exclusive TT against control | Wins / ties / losses | Mean change |
|---|---:|---:|
| Matched squared Frobenius penalty | 13 / 0 / 7 | +0.000145 |
| Constant and first-order paths only | 15 / 2 / 3 | +0.000141 |

The [50 fits and their additive controls](../results/press_structure.csv) produced only small average changes over 20 dataset-metric means. The exclusive fit trailed Frobenius on average for Plant and Pascal07. Plant also favored additive paths. Exclusive regularization produced 12.02% exact zeros before optional sparsification and Frobenius produced none. Both kept all factor rows active. These results give clearer evidence for sparsity than for an accuracy gain from regularization. The F1, Jaccard and AUC comparisons do not measure recovery of individual latent factors.

## Additional checks

[Two new five-fold rotations](../results/press_folds.csv) on Emotions, Plant and Scene use seeds 912301 and 912302 with GNU Octave 9.4. Each rotation tests every observation once, calibrates on it once and trains on it three times. The 3,978 observations are reused, so these rotations measure sensitivity to partitions. Relative to V4, V5 improved 31/36 dataset-format-metric means, averaging +0.005419. The two rotations averaged +0.004397 and +0.006441. V5 improved 35/36 means over off (+0.005843) and 26/36 over uncorrected (+0.003725). Against uncorrected the mean on Scene was −0.000492.

[Supplementary checks](../results/press_external.csv) use five folds of two different dataset versions. Each fold uses three groups for training, one for calibration and one for testing. EMO-DB has 535 single-emotion recordings. Groups are pairs of adjacent sorted speaker IDs. No speaker appears in multiple partitions of a fit. Yahoo has eight labels and uses seed 912303. To keep the design small and unsupervised, each view retains the 512 most common terms on the training rows before TF-IDF normalization. Across both tasks V5 won 21/24 means against the V4 transfer and 23/24 against off. No supplementary score enters the paper comparison.

## Sparsity

For a fixed response feature matrix M including an intercept, the ridge transfer depends on the individual codes B through the moments MᵀB. The optional refinement protects an active entry in each nonzero row, restricts the support, repairs the discarded moments using a QR basis and takes a projected descent step. It accepts changes only after checking the original training objective, active rows, moment error and refitted transfer coefficients. The existing map is retained to avoid flipping decisions at ties. Infeasible or ill-conditioned candidates can leave the original fit unchanged.

| TT training factors, 60% protocol | Original | V4 with refinement | V5 with refinement |
|---|---:|---:|---:|
| Nonzero entries across all factors | 1,540,421 | 341,451 | 350,947 |
| Fraction zero, full factors | 12.02% | 80.50% | 79.96% |
| Fraction zero, individual B | 6.90% | 88.76% | 88.11% |
| Active individual rows | 116,825 | 116,825 | 116,825 |

The percentages pool entries across 25 TT fits. Full factors include A, all C blocks and the shared and individual rows of B. Only individual B changes. The [V5 refinement](../results/sparse5_press.csv) reduced the objective on all 25 splits by a median 3.56%. The squared error fell while the penalty itself increased. The maximum absolute change after independently refitting the map was below 8.4e−14. The retained map gave identical validation and test scores. Median extra CPU time was 8.25% of fit time. [V4 results](../results/sparse5.csv) use the original feature basis. These results concern full training factors. They do not establish the paper's exact per-factor sparsity, and bring no extra inference savings because packing already removes individual rows. Dense matrices still allocate space for zeros.

## Efficiency

All timings use GNU Octave 9.4 with one BLAS thread on a shared CPU. Ratios divide the reference CPU time by the new CPU time. Each row summarizes the same 25 TT splits with 60% training. Disk access, external image PCA, compiling MEX binaries and metric evaluation are outside the timing windows.

| Fixed V4 model, one change at a time | Median speedup | Faster splits |
|---|---:|---:|
| [Training after feature construction](../results/fit5.csv) with backtracking screening | 1.285× | 19/25 |
| Training including the shared feature construction | 1.019× | 19/25 |
| [Frozen prediction](../results/infer5.csv) with tiled projection and contraction | 1.378× | 23/25 |

With `fastFit` enabled, the solver skipped 812 of 1,547 trial forward evaluations. The two paths returned identical factors, objective traces, scores and decisions. Each small task used four alternating training pairs per split. Each image task used one pair. All ten image splits were faster, with a median 1.928× for training after feature construction and 1.391× including that step. The prediction comparison used six alternating pairs of warmed full-batch calls per split, repeated within each pair for smaller batches. The maximum score difference was 1.39e−15 and no decisions changed.

| V4 to V5, complete models | Median speedup | Faster splits | V4 CPU seconds, sum | V5 CPU seconds, sum |
|---|---:|---:|---:|---:|
| [First run](../results/press_cpu.csv), fit | 1.035× | 14/25 | 146.388 | 152.752 |
| First run, predict | 1.270× | 17/25 | 2.491 | 2.299 |
| [Reversed order](../results/press_reverse.csv), fit | 1.016× | 15/25 | 105.099 | 99.843 |
| Reversed order, predict | 1.223× | 22/25 | 1.676 | 1.504 |

Each run alternated which model went first across splits. The second run reversed that order. Each model was trained once per split per run through calibration, packing and freezing. Prediction times use the median of four alternating warmed test batches for each split. V5 used PRESS, screened training and tiled inference, with optional sparsification disabled. Its frozen models used 0.99% more bytes in aggregate. All four metrics matched the V5 reference, with zero decision changes and a maximum score difference of 1.98e−14.

The summed prediction times fell by 7.73% and 10.28%. Total fit time rose by 4.35% in one run and fell by 5.00% in the other. The PRESS computation adds training work and the CPU load varied. These measurements support faster batch inference. A consistent end-to-end training gain remains unconfirmed.

Training can screen a proposed backtracking step when a projection provably exceeds its quadratic budget. For the linear block operator J, a normalized direction v from an oversized trial gives a lower bound ⟨Jᵀv, Δ⟩² on ‖JΔ‖². A conservative slack protects borderline trials. Every accepted step still passes the full descent checks. Frozen inference optionally computes the compact Nyström projection and TT/TR contractions in blocks of at most 256 rows. It falls back to the portable implementation for unsupported features or absent binaries.

## Reproduce and audit

Run the optional builds above before the native benchmarks. The following commands use the same relative paths as the offline report. Use a fresh checkout for measurements to preserve the published records.

```matlab
setup_mvmlpc
run_press('press_runs')
check_press_folds('results/press_folds.csv')
check_response_structure('results/press_structure.csv',[],[],@press_options)
bench_fit5('results/fit5.csv')
bench_infer5('results/infer5.csv')
bench_press('results/press_cpu.csv')
bench_press('results/press_reverse.csv',[],[],true)
bench_sparse5('results/sparse5.csv')
bench_sparse5('results/sparse5_press.csv',[],[],@press_options)
```

Use a new run directory after changes to data, code or settings. Each completed profile saves the validation and test score components without test labels. The first command below replays them against the original prepared labels. It checks the split indices, gains, validation rules, objective traces and test decisions. The other commands verify the published CSVs without raw data.

```sh
python tools/press_report.py --raw press_runs --output checked
python tools/press_report.py
python tools/check_press.py
```

To reproduce the supplementary checks, obtain the [EMO-DB zip](https://www.kaggle.com/datasets/piyushagni5/berlin-database-of-emotional-speech-emodb) and the [Yahoo archive](https://github.com/Weibin0504/MVML/blob/43cdb7b715df5938a8b14f834fc747d8ced780a7/yahoodataset.zip). The converter requires the exact pinned source archives. Install opensmile 2.6.0 and python_speech_features 0.6 only for extracting the audio features. The current study used previously prepared matrices with verified checksums. Run the following commands before calling `check_external('results/press_external.csv')` in MATLAB or Octave.

```sh
python tools/prepare_external.py --emodb535 emodb.zip --yahoo8 yahoo.zip
python tools/prepare_external.py --verify-only
```
