function [p,metrics]=demo_response(name,split,format,refit)
%DEMO_RESPONSE Run from the repository root after setup_mvmlpc.
% Returns a frozen model for mvmlpc_infer. The validation rule is fixed
% before an optional refit on training and validation data.
if nargin<1,name='emotions';end
if nargin<2,split=1;end
if nargin<3,format='TT';end
if nargin<4,refit=false;end
o=response_options(name,split,format);
[X,Y,I,J,T]=mv_data(name,split,true);
take=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
if refit
    m=mvmlpc_refit(take(I),Y(I,:),take(J),Y(J,:),o);
else
    m=mvmlpc_train(take(I),Y(I,:),take(J),Y(J,:),o);
end
p=mvmlpc_compile(m);
[S,H]=mvmlpc_infer(p,take(T));
metrics=mlpc_metrics(Y(T,:),S,H);
fprintf('%s %s gain %.3f, Jaccard %.5f, AUC %.5f, macro F1 %.5f, micro F1 %.5f\n',...
    name,format,p.gain,metrics.acc,metrics.auc,metrics.macro,metrics.micro);
end
