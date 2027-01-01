function run_refits(raw,out)
% Baseline results must be generated before this secondary protocol.
setup_mvmlpc
if nargin<1,raw='rerun';end
if nargin<2,out='refit';end
for multi=0:1
    if multi,names={'emotions','scene','plant','pascal07','mirflickr'};
    else,names={'birds','emotions','genbase','medical','yeast','rcv1s2'};end
    for i=1:numel(names)
        for s=1:5,kais_refit(names{i},multi,s,raw,out);end
    end
end
end
