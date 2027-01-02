function build_mv_predict(outdir)
%BUILD_MV_PREDICT Build the optional streaming predictor's CPU kernels.
src=fileparts(mfilename('fullpath'));
if nargin<1,outdir=src;end
if exist(outdir,'dir')~=7,mkdir(outdir);end
clear mv_rbf_mex mv_cosine_mex
for name={'mv_rbf_mex','mv_cosine_mex'}
    code=fullfile(src,[name{1},'.cpp']);
    if exist('OCTAVE_VERSION','builtin')
        mkoctfile('--mex',code,'-o',fullfile(outdir,[name{1},'.mex']));
    else
        mex('-outdir',outdir,code);
    end
end
addpath(outdir);rehash;
assert(exist('mv_rbf_mex','file')==3 && exist('mv_cosine_mex','file')==3);
end
