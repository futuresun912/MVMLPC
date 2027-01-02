# MVMLPC

MATLAB and GNU Octave implementation of **Multi-View Multi-Label Personalized Classification via Generalized Exclusive Sparse Tensor Factorization** ([Fei et al., KAIS 2025](https://doi.org/10.1007/s10115-025-02449-8)).

The model combines a shared predictor with an individual code for each example. It supports tensor train (TT), tensor ring (TR) and CP. The default estimates individual codes with a geometric median. An optional ridge map predicts them directly from the input views.

## Quick start

Run these commands from the repository root. Both demos generate the same two views and five labels locally. They use a fixed 60/20/20 split and need no downloads or compiler.

~~~matlab
demo_kais('TT')            % Original geometric-median transfer
demo_transfer('TR')        % Validation-selected ridge transfer
demo_transfer('CP',true)   % Add the optional pairwise correction
run_tests
~~~

## Your own data

Use a cell array of aligned numeric matrices, one per view. Each row describes one example. Supply binary label matrices with one column per label. Keep training, validation and test rows separate. For a single view, use a one-element cell array.

~~~matlab
setup_mvmlpc
opts = struct('format','TT');
model = mvmlpc_train(Xtrain,Ytrain,Xval,Yval,opts);
[scores,predictions] = mvmlpc_apply(model,Xtest);
metrics = mlpc_metrics(Ytest,scores,predictions);
~~~

For a frozen predictor, use the alternative below. It selects the transfer regularization and a support-preserving adjustment on validation data. The two switches control development-set refitting and an extra pairwise term. Both are disabled in this example.

~~~matlab
[p,history] = mvmlpc_train_path(Xtrain,Ytrain,Xval,Yval,opts,false,false);
[scores,predictions] = mvmlpc_infer(p,Xtest);
~~~

## Implementation

- [src](src) contains model fitting, prediction, evaluation and optional native kernels. See [mv_options.m](src/mv_options.m) for the base model settings.
- [tests](tests) contains numerical checks and regression tests. Run them with `run_tests`.
- For optional acceleration, run `build_mvmlpc`, `build_mv_design`, `build_mv_infer`, `build_mv_sweep` and `build_mv_batch` in order, then rerun the tests.

The [archived research tree](https://github.com/futuresun912/MVMLPC/tree/bbdba70dd63cb4af9c65d0b983f1bc749357666f) preserves the earlier benchmark scripts, data preparation instructions and result tables. The demos here use synthetic data and illustrate the APIs. This independent implementation includes extensions beyond the published method.

## Citation

~~~bibtex
@article{fei2025mvmlpc,
  title={Multi-View Multi-Label Personalized Classification via Generalized Exclusive Sparse Tensor Factorization},
  author={Fei, Luhuan and Lin, Weijia and Wang, Jiankun and Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  journal={Knowledge and Information Systems},
  volume={67}, number={9}, pages={8023--8057}, year={2025},
  doi={10.1007/s10115-025-02449-8}
}
~~~
