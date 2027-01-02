function o=response_options(name,split,format)
%RESPONSE_OPTIONS V4 response-based transfer with the adaptive calibration.
if nargin<3,format='TT';end
o=adaptive_options(name,split,format);
o.fastDesign=true;
o.responseCodes=true;
if strcmp(o.mode,'image'),o.rank=12;end
end
