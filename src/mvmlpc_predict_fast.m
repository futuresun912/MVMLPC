function [S,H]=mvmlpc_predict_fast(m,Q,fast)
%MVMLPC_PREDICT_FAST Stream the readout of a fitted or packed model.
% [S,H]=mvmlpc_predict_fast(m,Q) returns scores and calibrated decisions.
% fast=false disables the optional new kernel and cosine shortcuts only.
% Use mvmlpc_apply for separate global, local and coefficient diagnostics.
if nargin<3,fast=true;end
Z=mv_transform(Q,m.maps,fast);
n=size(Z{1},1);
base=m.F{end}(end,:);
if strcmp(m.opt.part,'global')
    u=repmat(base,n,1);
else
    if isfield(m,'codeMap')
        u=mv_codes(m,Z);
    else
        [ids,w]=mv_neighbors(m.X,Z,m.opt.k,true,fast);
        u=mv_codes(m,Z,ids,w);
    end
    u=base+m.gain*u;
end
% Training needs every projection and suffix for gradients. Prediction
% only needs the newest suffix, the next projection and its result.
c=m.shape;
for i=numel(Z):-1:1
    T=full(Z{i}*m.F{i+1});
    Z{i}=[];
    if c.cp
        u=T.*u;
    else
        u=mv_right(reshape(T,n,c.r(i),c.r(i+1)),u,c.o);
    end
    clear T
end
S=u*m.F{1}';
if nargout>=2,H=mlpc_decide(S,m.rule);end
end
