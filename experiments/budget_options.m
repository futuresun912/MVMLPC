function o=budget_options(name,split,format,compact)
%BUDGET_OPTIONS V7 with the full landmark basis or a smaller nested subset.
if nargin<3,format='TT';end
if nargin<4,compact=false;end
validateattributes(compact,{'logical'},{'scalar'});
o=shrink_options(name,split,format);
o.fastPress=compact;
o.labelShrink=false;
o.stableCut=true;
if compact
    o.landmarkLimit=256;
    if strcmp(o.mode,'image'),o.landmarkLimit=48;o.rank=10;end
end
end
