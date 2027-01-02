function build_mv_infer()
%BUILD_MV_INFER Optional blocked BLAS transform for mvmlpc_compile(m,true).
src=fileparts(mfilename('fullpath'));
cpp=fullfile(src,'mv_tile_mex.cpp');
clear mv_tile_mex
if exist('OCTAVE_VERSION','builtin')
    mkoctfile('--mex','-O3',cpp,'-o',fullfile(src,'mv_tile_mex.mex'));
else
    mex('-O','-R2018a','-outdir',src,cpp,'-lmwblas');
end
rehash;
assert(exist('mv_tile_mex','file')==3);
end
