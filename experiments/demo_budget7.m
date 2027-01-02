function [p,v,h]=demo_budget7(name,split,format,refit,compact,sparsify)
%DEMO_BUDGET7 Train V7 and return a frozen predictor, test metrics and trace.
% Set compact=true to reduce the landmark budget and image rank.
% The optional sixth argument refines the training codes before packing.
if nargin<1,name='emotions';end
if nargin<2,split=1;end
if nargin<3,format='TT';end
if nargin<4,refit=false;end
if nargin<5,compact=false;end
if nargin<6,sparsify=false;end
validateattributes(refit,{'logical'},{'scalar'});
o=budget_options(name,split,format,compact);
o.sparseCodes=sparsify;
[X,Y,I,J,T]=mv_data(name,split,true);
ix=@(rows)cellfun(@(x)x(rows,:),X,'UniformOutput',false);
train=@mvmlpc_train;
if refit,train=@mvmlpc_refit;end
[m,h]=train(ix(I),Y(I,:),ix(J),Y(J,:),o);
p=mvmlpc_compile(m,true,true);
[S,H]=mvmlpc_infer(p,ix(T));
v=mlpc_metrics(Y(T,:),S,H);
fprintf('%s %s compact %d, Jaccard %.5f, AUC %.5f, macro F1 %.5f, micro F1 %.5f\n',...
    name,format,compact,v.acc,v.auc,v.macro,v.micro);
end
