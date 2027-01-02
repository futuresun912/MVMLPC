function root=setup_mvmlpc()
%SETUP_MVMLPC Add only the implementation to the MATLAB or Octave path.
root=fileparts(mfilename('fullpath'));
addpath(fullfile(root,'src'));
end
