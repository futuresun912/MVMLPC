function run_adaptive(out,names,splits)
%RUN_ADAPTIVE Paired TT/TR/CP study with retrained and switched-off controls.
% No held-out labels in the saved profiles. Resume only in a matching folder.
if nargin<1,out='adaptive_runs';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,splits=1:5;end
if ~exist(out,'dir'),mkdir(out);end
for i=1:numel(names)
    for split=splits
        cache_profiles(names{i},split,out);
    end
end
end
