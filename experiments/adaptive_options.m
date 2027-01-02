function o=adaptive_options(name,split,format)
%ADAPTIVE_OPTIONS Training-selected ridge and a short tensor refinement.
if nargin<3,format='TT';end
o=transfer_options(name,split,format);
o.ridge=2.^(-4:4);
o.maxIter=4;
if strcmp(o.mode,'image')
    o.rank=10;
    o.standardizeRank=true;
    o.maxIter=2;
end
o.adaptive=true;
o.tailCoverage=.5;
o.gains=[0 16];
end
