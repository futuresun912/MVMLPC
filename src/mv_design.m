function [D,Zval]=mv_design(X,Y,Q,o)
% Training-only ridge initializer, fitted independently of test or validation.
% Select regularization by generalized cross-validation in the training set.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(o.seed,'twister');
Y=full(double(Y));[X,n]=mv_views(X);
if ~isreal(Y)||isempty(Y)||size(Y,1)~=n||any(Y(:)~=0 & Y(:)~=1)
    error('MV:labels','Expected matching binary labels.');end
fast=isfield(o,'fastDesign')&&o.fastDesign;
lean=isfield(o,'leanDesign') && o.leanDesign && o.warm && o.compact && ...
    any(strcmp(o.mode,{'lift','image'})) && ~any(cellfun(@issparse,X));
L=size(Y,2);
if isempty(o.rank)
    if numel(X)==1,k=min(64,L);elseif n>4000,k=min(L,8);else,k=min(16,L);end
else,k=min(o.rank,L);end
% Leave enough unrotated linear columns for the compact QR pivots.
cap=[];
if isfield(o,'landmarkLimit'),cap=o.landmarkLimit;end
if lean
    [Z,maps]=mv_prepare(X,Y,o.mode,true,fast,k+8,cap);
else
    [Z,maps]=mv_prepare(X,Y,o.mode,true,fast,[],cap);
    Zval=mv_transform(Q,maps,fast);
end
D=struct('X',{Z},'Y',Y,'maps',{maps},'warm',[]);
if ~o.warm,return;end
width=cellfun(@(z)size(z,2)-1,Z);
mu=mean(Y,1); R=Y-mu;
% Preserve the unpenalized intercept. Avoid copying all wide views twice.
if lean
    A=zeros(n,sum(width)); center=zeros(1,sum(width)); start=1;
    for v=1:numel(Z)
        idx=start:start+width(v)-1;
        avg=mean(Z{v},1);
        center(idx)=avg(1:end-1);
        A(:,idx)=Z{v}(:,1:end-1)-center(idx);
        start=start+width(v);
    end
    clear Z maps
else
    views=cellfun(@(z)z(:,1:end-1),Z,'UniformOutput',false);
    A=horzcat(views{:});
    center=full(mean(A,1));A=full(A)-center;
end
primal=size(A,2)<=n;
if primal,G=A'*A;else,G=A*A';end
% Only eigenvector-invariant products use the optional faster solver.
% Preserve the PCA basis and guard the compact QR against degeneracy.
divide=fast && size(G,1)>=128 && exist('mv_sym_mex','file')==3 && ...
    min(o.ridge)>1e-10*norm(G,1);
if divide
    [U,e]=mv_sym_mex((G+G')/2);e=max(0,e);
else
    [U,e]=eig((G+G')/2);e=max(0,diag(e));
end
if primal,B=U'*(A'*R);f=sum(B.^2,2)./max(1e-10,e);else,B=U'*R;f=sum(B.^2,2);end
a=reshape(o.ridge,1,[]); ratio=e./(e+a);
cost=(sum(R(:).^2)-sum((2*ratio-ratio.^2).*f,1))./max(1,n-1-sum(ratio,1)).^2;
[~,j]=min(cost);
% Roundoff can change model selection at a tie. Re-enter once with the
% reference implementation, also for unstable SVD/QR coordinates below.
if (divide || lean) && nnz(abs(cost-cost(j))<=1e-12*max(1,abs(cost(j))))>1
    o.fastDesign=false;o.leanDesign=false;[D,Zval]=mv_design(X,Y,Q,o);return
end
W=U*(B./(e+a(j)));
if ~primal,W=A'*W;end
press=isfield(o,'pressCodes') && o.pressCodes;
target=R;
if k<L
    if isfield(o,'standardizeRank') && o.standardizeRank
        % Weighted reduced-rank regression gives rare outputs a voice in
        % selecting the shared subspace. Restore label units in the head.
        scale=sqrt(.01+mu.*(1-mu));
        [~,s,V]=svd((A*W)./scale,'econ');
        V=V(:,1:min(k,size(V,2)));
        P=scale'.*V;
        W=(W./scale)*V;
        if press,target=(R./scale)*V;end
    else
        [~,s,P]=svd(A*W,'econ');P=P(:,1:min(k,size(P,2)));
        W=W*P;
        if press,target=R*P;end
    end
    if divide || lean
        sv=[diag(s);0];gaps=-diff(sv);
        if any(gaps(1:size(P,2))<1e-8*max(1,sv(1)))
            o.fastDesign=false;o.leanDesign=false;[D,Zval]=mv_design(X,Y,Q,o);return
        end
    end
else,P=eye(L);end

if press
    gram=[];
    if isfield(o,'fastPress') && o.fastPress && primal && n>=3*size(A,2)
        gram=G;
    end
    [shift,leverage]=mv_press_shift(A,U,e,a(j),primal,target-A*W,gram);
    clear gram
end
clear A G U B
C=mat2cell(W,width,size(P,2)); b=mat2cell(center,1,width);
for v=1:numel(C)
    offset=-b{v}*C{v};
    if o.compact && size(C{v},1)>size(C{v},2)+8
        % Preserve the entire fitted initialization and a small residual space.
        [J,Rv]=qr([C{v},eye(size(C{v},1),8)],0);
        if (divide || lean) && rcond(Rv)<1e-7
            o.fastDesign=false;o.leanDesign=false;[D,Zval]=mv_design(X,Y,Q,o);return
        end
        D.maps{v}=mv_compact_map(D.maps{v},J);
        if lean
            D.X{v}=[D.X{v}*[J;zeros(1,size(J,2))],ones(n,1)];
        else
            D.X{v}=[views{v}*J,ones(n,1)];
            Zval{v}=[Zval{v}(:,1:end-1)*J,ones(size(Zval{v},1),1)];
        end
        C{v}=J'*C{v};
    end
    C{v}=[C{v};offset];
end
% Apply validation queries once, after folding whitening into compact maps.
if lean,Zval=mv_transform(Q,D.maps,fast);end
D.warm=struct('W',{reshape(C,1,[])},'U',P,'mu',mu,'ridge',a(j),'gcv',cost);
if press
    D.warm.pressShift=shift;
    D.warm.leverage=leverage;
end
end
