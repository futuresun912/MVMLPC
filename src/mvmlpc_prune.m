function [best,info]=mvmlpc_prune(p,Q,V)
%MVMLPC_PRUNE Optional validation-only sparsification of a packed ridge fit.
%   p = mvmlpc_pack(mvmlpc_train(X,Y,Q,V,o)); % o.transfer = 'ridge'
%   [best,info] = mvmlpc_prune(p,Q,V);
% Supply the same held-out validation set used for calibration, never a test
% set or rows included in a refit. Only packed F entries can change. Model
% fields parameters/nonzeros still refer to the original, full training fit.
if ~isfield(p,'codeMap') || ~strcmp(p.opt.transfer,'ridge') || ...
        ~isempty(p.X) || size(p.F{end},1)~=1 || isempty(p.rule)
    error('MV:prune','Expected a calibrated, packed ridge model.');
end
V=full(double(V));
Z=mv_transform(Q,p.maps);
local=p.gain*mv_codes(p,Z);
[S,H,T]=mv_forward(Z,p.F,p.shape,p.F{end}+local);
D=mlpc_decide(S,p.rule);
base=mlpc_metrics(V,S,D);
mse=mean((S(:)-V(:)).^2);
before=sum(cellfun(@nnz,p.F));
info=struct('parameters',sum(cellfun(@numel,p.F)),'before',before,...
    'after',before,'fraction',0,'trials',0,'base',base,'validation',base,...
    'maxDrift',0,'mseDelta',0);
best=p;
% Replacing each path contribution by its magnitude bounds the mean
% absolute score change from deleting ONE coefficient. mv_grad includes a
% factor of two. For B the last gradient row is the shared global code.
% Re-evaluate joint masks since the bound does not cover interactions.
positive=@(a)cellfun(@abs,a,'UniformOutput',false);
X=positive(Z); F=positive(p.F); H=positive(H); T=positive(T);
E=ones(size(S))/(2*numel(S));
cost=cell(size(F)); peak=0;
for j=1:numel(F)
    g=mv_grad(E,X,F,p.shape,H,T,j);
    if j==numel(F),g=g(end,:);end
    w=F{j}.*g;
    peak=max(peak,max(w(:)));
    % Keep a nonzero representative even for a zero-sensitivity row.
    [v,k]=max(w,[],2);
    [~,fallback]=max(F{j},[],2);
    k(v==0)=fallback(v==0);
    w(sub2ind(size(w),(1:size(w,1))',k))=Inf;
    cost{j}=w;
end
% Nested masks, sparsest first. Evaluate each distinct candidate at most
% once. Cache the feature transforms and local code across the entire grid.
previous=-1;
for fraction=10.^(-2:-.5:-14)
    candidate=p.F;
    for j=1:numel(cost)
        candidate{j}(cost{j}<=fraction*peak)=0;
    end
    count=sum(cellfun(@nnz,candidate));
    if count==before,break;end
    if count==previous,continue;end
    previous=count;
    info.trials=info.trials+1;
    R=mv_forward(Z,candidate,p.shape,candidate{end}+local);
    drift=max(abs(R(:)-S(:)));
    if ~isfinite(drift) || drift>1e-3 || ~isequal(mlpc_decide(R,p.rule),D)
        continue
    end
    delta=mean((R(:)-V(:)).^2)-mse;
    if delta>1e-6,continue;end
    val=mlpc_metrics(V,R,D);
    % Decisions fix all three binary metrics. Also guard both AUC variants.
    if val.auc+1e-12<base.auc || val.auc_label+1e-12<base.auc_label,continue;end
    best.F=candidate;
    info.fraction=fraction;info.after=count;
    info.maxDrift=drift;info.mseDelta=delta;info.validation=val;
    return
end
end
