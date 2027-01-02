function o=shrink_options(name,split,format)
%SHRINK_OPTIONS V6 with V5 factors, label calibration and optional fast paths.
if nargin<3,format='TT';end
o=press_options(name,split,format);
o.labelShrink=true;
o.fastFit=true;
o.leanDesign=true;
o.fastSweep=true;
end
