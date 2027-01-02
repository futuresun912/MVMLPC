function [p,metrics,h]=demo_shrink(name,split,format,refit,sparsify)
%DEMO_SHRINK V6 validation-calibrated PRESS transfer with frozen inference.
% For the three-format API see mvmlpc_train_formats.
if nargin<1,name='emotions';end
if nargin<2,split=1;end
if nargin<3,format='TT';end
if nargin<4,refit=false;end
if nargin<5,sparsify=false;end
[p,metrics,h]=demo_press(name,split,format,refit,sparsify,@shrink_options);
end
