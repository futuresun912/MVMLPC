function build_mv_transfer(outdir)
%BUILD_MV_TRANSFER Compile optional CPU kernels for MATLAB or Octave.
% Defaults to the source directory. An alternate path is added this session.
src=fileparts(mfilename('fullpath'));
if nargin<1, outdir=src; end
if exist(outdir,'dir')~=7, mkdir(outdir); end
clear mv_weber_mex mv_topk_mex mv_cross_mex
for name={'mv_topk_mex','mv_weber_mex','mv_cross_mex'}
    code=fullfile(src,[name{1},'.cpp']);
    if exist('OCTAVE_VERSION','builtin')
        mkoctfile('--mex',code,'-o',fullfile(outdir,[name{1},'.mex']));
    else
        mex('-outdir',outdir,code);
    end
end
addpath(outdir); rehash;
assert(exist('mv_topk_mex','file')==3 && exist('mv_weber_mex','file')==3 ...
    && exist('mv_cross_mex','file')==3);
end
