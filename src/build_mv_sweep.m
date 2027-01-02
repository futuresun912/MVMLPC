function build_mv_sweep()
%BUILD_MV_SWEEP Optional native prefix contractions for fastSweep.
src=fileparts(mfilename('fullpath'));
cpp=fullfile(src,'mv_sweep.cpp');
clear mv_sweep
if exist('OCTAVE_VERSION','builtin')
    % Read Octave's arrays through const views instead of copying a cell of
    % large cores through its MEX interface.
    mkoctfile('-DMV_OCTAVE','-O3','-ffp-contract=off',cpp,'-o',fullfile(src,'mv_sweep.oct'));
else
    mex('-O','-R2018a','-outdir',src,cpp);
end
rehash;
assert(exist('mv_sweep','file')==3);
end
