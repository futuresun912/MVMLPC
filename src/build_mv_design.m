function build_mv_design()
%BUILD_MV_DESIGN Optional LAPACK accelerator for the training Gram matrix.
src=fileparts(mfilename('fullpath'));
cpp=fullfile(src,'mv_sym_mex.cpp');
clear mv_sym_mex
if exist('OCTAVE_VERSION','builtin')
    mkoctfile('--mex','-O3',cpp,'-o',fullfile(src,'mv_sym_mex.mex'));
else
    mex('-O','-R2018a','-outdir',src,cpp,'-lmwlapack');
end
rehash;
[U,e]=mv_sym_mex([3 1;1 3]);
assert(norm(U*diag(e)*U'-[3 1;1 3],'fro')<1e-10);
end
