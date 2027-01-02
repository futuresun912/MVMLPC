function basis=mv_pair_basis(m,D)
%MV_PAIR_BASIS Global response to moving one view away from its train mean.
% Contract unit directions once. Each remaining view stays at its mean,
% including its constant channel. No training rows are needed at prediction.
mu=mean(D.Y,1);
basis.scale=sqrt(.01+mu.*(1-mu));
center=cellfun(@(x)full(mean(x,1)),D.X,'UniformOutput',false);
basis.W=cell(size(center));
for v=1:numel(center)
    d=numel(center{v})-1;
    probes=cellfun(@(u)repmat(u,d,1),center,'UniformOutput',false);
    probes{v}=[eye(d),zeros(d,1)];
    W=mv_forward(probes,m.F,m.shape,repmat(m.F{end}(end,:),d,1));
    basis.W{v}=[W;-center{v}(1:d)*W];
end
end
