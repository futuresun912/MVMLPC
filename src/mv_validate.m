function [m,val]=mv_validate(m,Y,V,G,L)
if isempty(V)||~isequal(size(G),size(V))||any(V(:)~=0&V(:)~=1)
    error('MV:validation','Expected aligned binary validation labels.');end
if isfield(m.opt,'adaptive') && m.opt.adaptive
    if nargout>1
        [m,val]=mv_adaptive(m,Y,V,G,L);
    else
        m=mv_adaptive(m,Y,V,G,L);
    end
    return
end
gains=m.opt.gains(:)';
if ~strcmp(m.opt.part,'both'),gains=1;end
best=-Inf;
for a=gains
    s=G+a*L;
    [r,~,v]=mlpc_calibrate(Y,s,V);
    mse=mean((s(:)-V(:)).^2);
    q=(v.acc+v.macro+v.micro+v.auc)/4-.25*mse;
    if q>best
        best=q; m.rule=r; m.gain=a;val=v;
    end
end
if isfield(m.opt,'balance') && m.opt.balance
    s=G+m.gain*L;
    m.rule=mv_balance(Y,V,s,m.rule);
    val=mlpc_metrics(V,s,mlpc_decide(s,m.rule));
end
end
