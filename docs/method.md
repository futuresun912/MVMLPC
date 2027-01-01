# Solver and validation

The implementation follows the model family in [Fei et al.](https://doi.org/10.1007/s10115-025-02449-8) and the [public manuscript](https://doi.org/10.21203/rs.3.rs-3804748/v1). Source code for the authors' own experiments was unavailable when this implementation was built. Earlier MLPC routines provided the calibration, evaluation, proximal and single-view feature utilities.

## Factorization

A label core A, a feature core C for each view, and a sample core B define the predictor. The final row of B is a shared vector. During training the boundary vector for sample i is the shared row plus row i. A constant channel per view preserves lower interaction orders. TT, two-boundary TR and CP contract directly without allocating a full coefficient tensor. The objective is unnormalized squared error plus the grouped penalties on C with weight lambda1 and on A and B with weight lambda2.

Each row contributes the p-th power of the pq/(p+q) quasi-norm. At p=q=2 the update uses the exact squared-L1 proximal map. The other three choices use fixed-selector majorization. The auxiliary variables can be reconstructed by mv_selectors. Each accepted block update checks curvature and objective descent. The cached implementation reuses right contractions during a sweep. The compiled CPU kernels are optional.

## Two ways to transfer the individual boundary

The default Weber estimator uses up to five neighbors under the product of per-view cosine similarities. Negative weights are clipped after ranking. It computes a weighted geometric median using a metric induced by the coefficient tensor. Zero mass falls back to the shared contribution.

The optional ridge estimator learns a map from compact, concatenated training views Z to the fitted individual rows of B. Remove the per-view constant channels. With centered matrices X and R, fit

```math
W = (X^T X + \lambda I)^{-1} X^T R, \qquad
\lambda = 0.1\,\mathrm{trace}(X^T X)/d .
```

The implementation solves the smaller of the feature and sample systems and uses a mean-only prediction on a constant design. The intercept is the training mean code minus the training feature mean times W. The query boundary is the shared vector plus the calibrated gain times its predicted code. The transfer depends on the fitted local tensor codes. It does not regress raw labels a second time. For d features and r boundary coordinates this stage uses O(dr) time per query, independent of training set size. It is an alternative estimator with its own accuracy profile.

Use mvmlpc_pack after calibration. It removes the training code rows, their feature index and the Weber Gram matrix when prediction permits. The model keeps its transform parameters and landmarks. Packing is not anonymization. For example, the Yeast PRESS transform retains training references. The model's nonzero and parameter counts refer to the original fit.

## Extensions and controls

The compact design uses a GCV ridge initialization, an output-aligned projection with eight residual directions where possible, dense Nyström features, or sparse text transforms. Yeast uses cross-fitted features. In the fused Nyström path, whitening is multiplied into the final low-rank projection once. Training views are reused. Test rows never define the feature map. Missing original random seeds, alternative rank choices, image PCA limits and the added feature maps preclude exact reproduction.

The code-transfer experiment fixes the same gain grid for all three tensor formats. It includes zero so that validation can suppress an unhelpful individual prediction. The score utility for choosing a gain averages Jaccard, AUC and both F1s, then subtracts a quarter of the mean squared error. The optional balanced decision rule optimizes Jaccard + 3 times macro F1 + micro F1 on validation. It changes binary decisions only. The separate 80% refit freezes gain and decision rule before adding validation rows to the training set. External image PCA stays fixed. Internal transformations and GCV are refit.

The global control retrains TT with all individual rows suppressed. The noLocal control uses the joint TT fit and sets its local gain to zero before fitting its own decision rule. These probe different effects. The earlier Weber study used the gain grid [0.05, 0.25, 0.5, 1]. Its comparison with the new grid [0, 0.25, 0.5, 1, 2] measures both changes together. For the earlier ablations, global, local and Frobenius controls were retrained. All remaining interventions retained the same TT fit and recalibrated thresholds. The warm control uses only the ridge initialization. The additive intervention removes paths with two or more nonconstant views while holding the transferred codes fixed.

## Metrics and scope

ACC is example Jaccard with empty union counted as zero. AUC ranks within each example, credits ties by half and assigns zero to undefined rows. AUC over valid rows and label AUC excluding constant labels are available separately. Macro F1 includes all labels, with zero for undefined contributions. Micro F1 pools counts. The original edge conventions are unknown. Some Birds and Genbase numbers exceed the attainable bounds under these choices on our splits. Each target comparison uses the unrounded five-holdout mean against the corresponding published mean, without choosing the best format or protocol per cell. A match is not a significance test.

Datasets, ranks and hyperparameters are never chosen by loading the reference tables inside the solver. Test splits overlap across holdouts and were used for prior development comparisons. Treat the results as retrospective benchmark evidence.
