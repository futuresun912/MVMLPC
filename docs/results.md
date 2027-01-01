# Results and limits

## Multi-view classification

The new transfer map predicts the fitted sample codes by ridge regression. We evaluated all three tensor formats using five seeded holdouts on the five public multi-view tasks with matching sample counts, feature widths and label counts. The journal's [Table 6](https://link.springer.com/article/10.1007/s10115-025-02449-8/tables/6) has 24 further targets on EmoDB and Yahoo for which the available versions differ. They are excluded.

| Training protocol | Previous Weber with balance | Ridge transfer with balance | Mean change across 60 cells |
|---|---:|---:|---:|
| 60% training, 20% validation, 20% test | 59 / 60 | 60 / 60 | −0.001508 |
| 80% refit with frozen calibration, 20% test | 60 / 60 | 60 / 60 | −0.000213 |

A cell is one five-holdout mean for one dataset, tensor format and metric. All four metrics are maximized. Both rows use the same test rows. On Plant CP, macro F1 at 60% was 0.256736 ± 0.021271, compared with 0.255601 for Weber and 0.256 in the paper. This narrow margin is much smaller than the across-split standard deviation. The new estimator reaches the reference values while slightly reducing the average score compared with Weber. The gain grids also differ. This is a comparison of complete configurations.

- [Per-split scores](../results/code_fits.csv) cover TT, TR, CP, retrained global TT and TT with the local contribution disabled.
- [Means and standard deviations](../results/code_summary.csv) also report two AUC sensitivity checks.
- [All 120 protocol-specific comparisons](../results/code_comparison.csv) keep both training budgets separate. The reference column is the published value for the same tensor format.

The calibration replay recomputed all 125 gain and decision rules from training labels, validation labels and saved validation scores. Reapplying the rules to the stored continuous scores reproduced all 11,790,600 binary decisions across both training budgets. This checks the decisions, not the individual contributions to each saved test score. No test labels enter model fitting or calibration.

## What the controls show

| TT compared with | 60% wins / ties / losses | 80% wins / ties / losses | 80% mean difference |
|---|---:|---:|---:|
| Separately retrained global model | 7 / 0 / 13 | 11 / 0 / 9 | +0.001272 |
| Same joint model with local scores disabled | 10 / 0 / 10 | 13 / 0 / 7 | +0.001721 |

Each row covers five datasets and four metrics. Eight of the 75 main fits selected a local gain of zero. Individual codes help in some settings, particularly after refit. The results do not support a uniform advantage. The [previous controls](../results/contrasts.csv) also show mixed effects from high-order interactions, regularizer choices and TR versus TT or CP. In particular the warm initializer itself was highly competitive. Retain it as a baseline.

The earlier Weber study measured 63/72 single-view targets in Table 5 at or above the paper mean. In Table 7, 45/48 single-view and 48/48 multi-view targets met the reference. The new transfer study covers Table 6 only. The four penalty settings in Table 7 reuse TT for p=q=2, so counts from different tables should not be added. See [earlier matching results](../results/comparison.csv).

## Efficiency

GNU Octave 9.4 with single-threaded OpenBLAS. Each row gives the median of four alternating CPU-time ratios after warm-up on the first split. Prediction includes the fitted view transform, code transfer and TT contraction with unit gain. Fit time, disk access, compilation and external image PCA are excluded. Both paths use the same fitted TT cores and the same optimized view transform. The references are implementations in this project.

| Dataset | Weber to packed ridge prediction speedup | Model bytes saved |
|---|---:|---:|
| Emotions | 1.60× | 21.8% |
| Plant | 1.51× | 10.0% |
| Scene | 1.24× | 22.7% |
| Pascal07 | 27.01× | 89.7% |
| MIRFlickr | 46.28× | 95.5% |

[Paired CPU timings](../results/transfer_v2.csv) include the one-time fit of the ridge map separately. Memory is the retained model size from whos, excluding external image projection files. The two estimators may produce different scores. Packing the ridge estimator by removing unused training rows caused zero score change in all 20 timed pairs. Small tasks showed timing noise, including slower individual trials.

A separate [feature preparation benchmark](../results/preparation_v2.csv) changes only the computation. Training projection reuse and folding Nyström whitening into the output projection accelerated query transformation by a median 1.86× across 16 pairs. On an independent comparison against the prior first-split implementation for all five datasets, the maximum change in the Weber TT score was below 5e-14 and no decisions changed. Do not multiply these ratios by the transfer ratios.

## Sparsity and iteration budgets

The predictive runs stop after 4, 5 or 9 sweeps. Earlier 1,000-sweep controls on six smaller tasks reached relative tolerance 1e-4 in 104/120 fits. [Long fits](../results/long_fits.csv) and [aggregate metrics](../results/long_summary.csv) are separate from the short-budget tables.

In a [dense-start diagnostic on Scene](../results/scene_long.csv), all groups stayed active. At lambda 10 the A, B, C1 and C2 zero fractions were 60.00%, 94.98%, 95.44% and 99.58% at sweep 620. Six of eight fractions across two strengths reached the manuscript figure values, with both C1 fractions falling short. These are separate fits with original views and ranks (5, 74, 20). The highest sparsity and the predictive results do not describe a single model.

In the [synthetic experiments](../results/synthetic.csv) the manuscript penalty strengths did not recover the same structure. With the initial penalty rescaled, the second panel's effective map support F1 averaged 0.8728 versus 0.6505 under Frobenius regularization. Probe errors remained high. There is no evidence here of exact recovery of the latent factors.

Run `setup_mvmlpc` before the optional diagnostics.

```matlab
check_budget('long')
scene_sparsity('scene_short.csv')
scene_sparsity('scene_long.csv',1000,[1 10],{'exclusive'})
run_synthetic('synthetic_check.csv')
```
