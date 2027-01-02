function run_response(out,names,splits)
%RUN_RESPONSE Fit paired response and linear transfers on identical cores.
if nargin<1,out='response_runs';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,splits=1:5;end
if ~exist(out,'dir'),mkdir(out);end
for i=1:numel(names)
    for split=splits
        cache_profiles(names{i},split,out,true);
    end
end
end
