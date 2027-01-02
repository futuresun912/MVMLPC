function [p,v,h]=demo_transfer(format,usePairs)
%DEMO_TRANSFER Validation-selected code transfer on the same synthetic split.
%   demo_transfer() or demo_transfer('CP',true)
if nargin<1,format='TT';end
if nargin<2,usePairs=false;end
setup_mvmlpc();
[X,Y,I,J,T]=mv_demo_data();
ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
o=struct('format',format,'mode','linear','maxIter',8,'seed',17);
[p,h]=mvmlpc_train_path(ix(I),Y(I,:),ix(J),Y(J,:),o,false,usePairs);
[S,H]=mvmlpc_infer(p,ix(T));
v=mlpc_metrics(Y(T,:),S,H);
fprintf('PRESS %s  Jaccard %.4f  AUC %.4f  Macro F1 %.4f  Micro F1 %.4f\n',...
    format,v.acc,v.auc,v.macro,v.micro);
end
