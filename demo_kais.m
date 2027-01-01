function [m,metrics]=demo_kais()
% Small multi-view demonstration using the first Emotions split.
setup_mvmlpc();
[X,Y,I,J,T]=mv_data('emotions',1,true);
ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
o=kais_config('emotions',true,1);
o.format='TT';o.balance=true;
[m,h]=mvmlpc_refit(ix(I),Y(I,:),ix(J),Y(J,:),o);
[S,H]=mvmlpc_apply(m,ix(T));
metrics=mlpc_metrics(Y(T,:),S,H);
fprintf('TT refit using %d sweeps. Test Jaccard %.4f, AUC %.4f, macro F1 %.4f, micro F1 %.4f\n',...
    h.iterations,metrics.acc,metrics.auc,metrics.macro,metrics.micro);
end
