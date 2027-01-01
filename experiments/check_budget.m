function check_budget(out,id)
% Matched long-budget controls on six smaller tasks, separate from Tables 5-7.
% Never resume from a short-budget run. Verify the objective prefix offline.
if nargin<1,out='long';end
if nargin<2,id=1:6;end
names={'birds','emotions','genbase','emotions','plant','scene'};
for j=id
    for split=1:5
        arms={'TT','global','local','ridge'};
        kais_split(names{j},j>3,split,out,arms,1000);
    end
end
end
