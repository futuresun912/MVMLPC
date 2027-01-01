function run_transfer(out,names,splits)
% All five comparable multi-view tasks, validation frozen before refit.
if nargin<1,out='runs';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,splits=1:5;end
for j=1:numel(names)
    for s=splits,transfer_split(names{j},s,out);end
end
end
