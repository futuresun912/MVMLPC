function root=setup_mvmlpc()
% Add only the public implementation, experiments and tests.
root=fileparts(mfilename('fullpath'));
addpath(fullfile(root,'src'),fullfile(root,'tests'),fullfile(root,'experiments'));
end
