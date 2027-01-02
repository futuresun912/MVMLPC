function o=press_options(name,split,format)
%PRESS_OPTIONS Fixed V5 settings, shared across all five tasks and formats.
if nargin<3,format='TT';end
o=response_options(name,split,format);
o.pressCodes=true;
end
