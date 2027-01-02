function [p,metrics,history]=demo_press(name,split,format,refit,sparsify,options)
%DEMO_PRESS Accelerated V5. setup_mvmlpc; [p,v,h]=demo_press('emotions')
% To retain the sparse factors, use mvmlpc_train before mvmlpc_compile.
if nargin<1,name='emotions';end
if nargin<2,split=1;end
if nargin<3,format='TT';end
if nargin<4,refit=false;end
if nargin<5,sparsify=false;end
if nargin<6,options=@press_options;end
o=options(name,split,format);
o.fastFit=true;
o.sparseCodes=sparsify;
[X,Y,I,J,T]=mv_data(name,split,true);
take=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
fit=@mvmlpc_train;
if refit,fit=@mvmlpc_refit;end
[m,history]=fit(take(I),Y(I,:),take(J),Y(J,:),o);
p=mvmlpc_compile(m,true);
[S,H]=mvmlpc_infer(p,take(T));
metrics=mlpc_metrics(Y(T,:),S,H);
fprintf('%s %s gain %.3f, Jaccard %.5f, AUC %.5f, macro F1 %.5f, micro F1 %.5f\n',...
    name,format,p.gain,metrics.acc,metrics.auc,metrics.macro,metrics.micro);
end
