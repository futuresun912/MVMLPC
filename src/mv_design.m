function [D,Zval]=mv_design(X,Y,Q,o)
% Training-only ridge initializer, fitted independently of test or validation.
% Select regularization by generalized cross-validation in the training set.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(o.seed,'twister');
Y=full(double(Y));[X,n]=mv_views(X);
if ~isreal(Y)||isempty(Y)||size(Y,1)~=n||any(Y(:)~=0 & Y(:)~=1)
    error('MV:labels','Expected matching binary labels.');end
fast=isfield(o,'fastDesign')&&o.fastDesign;
[Z,maps]=mv_prepare(X,Y,o.mode,true,fast);
Zval=mv_transform(Q,maps,fast);
D=struct('X',{Z},'Y',Y,'maps',{maps},'warm',[]);
if ~o.warm,return;end
width=cellfun(@(z)size(z,2)-1,Z);
views=cellfun(@(z)z(:,1:end-1),Z,'UniformOutput',false);
A=horzcat(views{:}); mu=mean(Y,1); R=Y-mu;
% A sparse text matrix can have a nonzero mean. Use an unpenalized bias.
center=full(mean(A,1));A=full(A)-center;
primal=size(A,2)<=n;
if primal,G=A'*A;else,G=A*A';end
% Only eigenvector-invariant products use the optional faster solver.
% Keep the original PCA and kernel eigenbasis for all fitted maps.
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
if divide && nnz(abs(cost-cost(j))<=1e-12*max(1,abs(cost(j))))>1
    o.fastDesign=false;[D,Zval]=mv_design(X,Y,Q,o);return
end
W=U*(B./(e+a(j)));
if ~primal,W=A'*W;end
press=isfield(o,'pressCodes') && o.pressCodes;
L=size(Y,2);target=R;
if isempty(o.rank)
    if numel(X)==1,k=min(64,L);elseif n>4000,k=min(L,8);else,k=min(16,L);end
else,k=min(o.rank,L);end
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
    if divide
        sv=[diag(s);0];gaps=-diff(sv);
        if any(gaps(1:size(P,2))<1e-8*max(1,sv(1)))
            o.fastDesign=false;[D,Zval]=mv_design(X,Y,Q,o);return
        end
    end
else,P=eye(L);end

if press
    [shift,leverage]=mv_press_shift(A,U,e,a(j),primal,target-A*W);
end
C=mat2cell(W,width,size(P,2)); b=mat2cell(center,1,width);
for v=1:numel(C)
    offset=-b{v}*C{v};
    if o.compact && size(C{v},1)>size(C{v},2)+8
        % Preserve the entire fitted initialization and a small residual space.
        [J,Rv]=qr([C{v},eye(size(C{v},1),8)],0);
        if divide && rcond(Rv)<1e-7
            o.fastDesign=false;[D,Zval]=mv_design(X,Y,Q,o);return
        end
        D.maps{v}=mv_compact_map(D.maps{v},J);
        D.X{v}=[views{v}*J,ones(n,1)];
        Zval{v}=[Zval{v}(:,1:end-1)*J,ones(size(Zval{v},1),1)];
        C{v}=J'*C{v};
    end
    C{v}=[C{v};offset];
end
D.warm=struct('W',{reshape(C,1,[])},'U',P,'mu',mu,'ridge',a(j),'gcv',cost);
if press
    D.warm.pressShift=shift;
    D.warm.leverage=leverage;
end
end
