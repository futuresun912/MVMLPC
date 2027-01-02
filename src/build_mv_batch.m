function build_mv_batch(scalar)
%BUILD_MV_BATCH Optional dense PRESS inference after build_mv_infer.
% Pass true to force portable scalar exponentials on every platform.
if nargin<1,scalar=false;end
validateattributes(scalar,{'logical'},{'scalar'});
src=fileparts(mfilename('fullpath'));
cpp=fullfile(src,'mv_batch_mex.cpp');
flags={};
if scalar,flags={'-DMV_SCALAR_EXP'};end
clear mv_batch_mex
if exist('OCTAVE_VERSION','builtin')
    mkoctfile('--mex','-O3',flags{:},cpp,'-o',fullfile(src,'mv_batch_mex.mex'));
else
    mex('-O','-R2018a','-outdir',src,flags{:},cpp,'-lmwblas');
end
rehash;
assert(exist('mv_batch_mex','file')==3);
end
