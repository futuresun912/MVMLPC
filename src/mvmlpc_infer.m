function [S,H]=mvmlpc_infer(p,Q,strict)
%MVMLPC_INFER Predict a batch with a frozen mvmlpc_compile model.
% The optional one-exp kernel can differ by roundoff near decision ties.
% Pass strict=true to use the reference two-exp kernel and disable batching.
if nargin<3,strict=false;end
if ~isfield(p,'kind') || ~strcmp(p.kind,'compiled')
    error('MV:infer','Use mvmlpc_compile before inference.');
end
tiled=false;batch=false;
if p.fused
    if ~strict && isfield(p,'tiled') && p.tiled && exist('mv_tile_mex','file')==3 && ...
            iscell(Q) && all(cellfun('isclass',Q(:),'double')) && ~any(cellfun(@issparse,Q(:)))
        batch=isfield(p,'batch') && p.batch && exist('mv_batch_mex','file')==3;
        if batch
            [Z,u]=mv_batch_mex(Q,p.maps,p.codeMap,p.gain,p.F{end});
        else
            Z=mv_tile_mex(Q,p.maps);
        end
        tiled=true;
    else
        Z=project(Q,p.maps,strict);
    end
else
    Z=mv_transform(Q,p.maps,true);
end
n=size(Z{1},1);
if p.gain==0
    u=repmat(p.F{end},n,1);
elseif ~batch
    u=p.F{end}+p.gain*mv_codes(p,Z);
end
% The streamed path releases Z one view at a time below.
if isfield(p,'pairTerm')
    a=p.pairTerm;
    extra=a.weight*(mv_pair_scores(Z,a)-a.offset);
end
c=p.shape;
if tiled && ~c.cp
    u=mv_tile_mex(Z,p.F,u,c.o);
else
    for v=numel(Z):-1:1
        T=full(Z{v}*p.F{v+1});
        Z{v}=[];
        if c.cp
            u=T.*u;
        else
            u=mv_right(reshape(T,n,c.r(v),c.r(v+1)),u,c.o);
        end
        T=[];
    end
end
S=u*p.F{1}';
if isfield(p,'pairTerm'),S=S+extra;end
if nargout>1,H=mlpc_decide(S,p.rule);end
end

function Z=project(Q,maps,strict)
d=numel(maps);
if ~iscell(Q) || ~isvector(Q) || numel(Q)~=d
    error('MV:views','Expected one matrix per view.');
end
n=size(Q{1},1);Z=cell(1,d);one=ones(n,1);
lift=~strict && exist('mv_lift_mex','file')==3;
native=~lift && exist('mv_rbf_mex','file')==3;
for v=1:d
    a=Q{v};m=maps{v};
    if ~(isnumeric(a)||islogical(a)) || ~isreal(a) || isempty(a) || ...
            ~ismatrix(a) || size(a,1)~=n || size(a,2)~=m.d || ...
            (~issparse(a) && ~all(isfinite(a(:)))) || (issparse(a) && ~all(isfinite(nonzeros(a))))
        error('MV:features','Invalid data or dimensions in view %d.',v);
    end
    a=double(a);
    if isempty(m.proj)
        b=(full(a(:,1:numel(m.center)))-m.center)/m.scale;
    elseif issparse(a) && ~m.clip && isscalar(m.scale)
        b=(a*m.proj-m.center*m.proj)/m.scale;
    else
        b=(full(a)-m.center)./m.scale;
        if m.clip,b=min(5,max(-5,b));end
        b=b*m.proj;
    end
    b=b/m.rms;
    if lift
        K=mv_lift_mex(b,m.norm2,b*(2*m.landmarks)');
    elseif native
        K=mv_rbf_mex(sum(b.^2,2),m.norm2,2*b*m.landmarks');
    else
        D=max(0,sum(b.^2,2)+m.norm2'-2*b*m.landmarks');
        K=.5*(exp(-D)+exp(-.25*D));
    end
    z=sqrt(.30)*(b*m.reduce)+sqrt(.70)*(K*m.white-m.offset);
    Z{v}=[z/sqrt(d),one];
    K=[];
end
end
