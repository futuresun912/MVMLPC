function [m,v]=demo_kais(format)
%DEMO_KAIS Original geometric-median code transfer on two generated views.
%   demo_kais() or demo_kais('TR') or demo_kais('CP')
if nargin<1,format='TT';end
setup_mvmlpc();
[X,Y,I,J,T]=mv_demo_data();
ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
o=struct('format',format,'mode','linear','maxIter',8,'seed',17);
m=mvmlpc_train(ix(I),Y(I,:),ix(J),Y(J,:),o);
[S,H]=mvmlpc_apply(m,ix(T));
v=mlpc_metrics(Y(T,:),S,H);
fprintf('Weber %s  Jaccard %.4f  AUC %.4f  Macro F1 %.4f  Micro F1 %.4f\n',...
    format,v.acc,v.auc,v.macro,v.micro);
end
