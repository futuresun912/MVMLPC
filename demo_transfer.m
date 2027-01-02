function [p,metrics]=demo_transfer(name,split,format,refit,adaptive)
%DEMO_TRANSFER Train with a held-out calibration set and pack for deployment.
% Defaults to two-view Emotions and the 60% training protocol.
if nargin<1,name='emotions';end
if nargin<2,split=1;end
if nargin<3,format='TT';end
if nargin<4,refit=false;end
if nargin<5,adaptive=false;end
if adaptive
    setup_mvmlpc();
    o=adaptive_options(name,split,format);
else
    o=transfer_options(name,split,format);
end
[X,Y,I,J,T]=mv_data(name,split,true);
ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
if refit
    m=mvmlpc_refit(ix(I),Y(I,:),ix(J),Y(J,:),o);
else
    m=mvmlpc_train(ix(I),Y(I,:),ix(J),Y(J,:),o);
end
p=mvmlpc_pack(m);
if adaptive
    [S,H]=mvmlpc_predict_fast(p,ix(T));
else
    [S,H]=mvmlpc_apply(p,ix(T));
end
metrics=mlpc_metrics(Y(T,:),S,H);
fprintf('%s %s gain %.2f, Jaccard %.5f, AUC %.5f, macro F1 %.5f, micro F1 %.5f\n',...
    name,format,p.gain,metrics.acc,metrics.auc,metrics.macro,metrics.micro);
end
