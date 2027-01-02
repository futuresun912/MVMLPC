function build_mvmlpc()
% Optional CPU MEX extensions. Skip this step to use only MATLAB code.
root=setup_mvmlpc(); old=pwd;g=onCleanup(@()cd(old)); %#ok<NASGU>
cd(fullfile(root,'src'));
for file={'mv_chain_mex.cpp','mv_lift_mex.cpp','mlpc_yeast_l1_mex.cpp','mlpc_prox_v8_mex.cpp','mlpc_counts_v11_mex.cpp','mv_topk_mex.cpp','mv_weber_mex.cpp','mv_cross_mex.cpp'}
    if exist('OCTAVE_VERSION','builtin')
        mkoctfile('--mex','-O3',file{1});
    else
        mex('-O','-R2018a',file{1});
    end
end
rehash;
build_mv_predict();
end
