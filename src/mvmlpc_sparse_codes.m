function [out,info]=mvmlpc_sparse_codes(m,Y,pressShift)
%MVMLPC_SPARSE_CODES Thin individual codes while preserving ridge transfer.
%   [s,info]=mvmlpc_sparse_codes(m,Ytrain)
% m must be an unpacked, joint response-code fit with p=q=2. Supply
% exactly its training labels in training order. For PRESS use the third
% argument D.warm.pressShift from the same design. Validation is unnecessary.
%
% Only individual B rows change. Refitting the ridge transfer on these rows
% must reproduce the existing coefficients. We retain the original code map
% to avoid roundoff at ties. The packed predictor already discards these rows.
if nargin<3,pressShift=[];end
if ~isstruct(m)||~isfield(m,'X')||isempty(m.X)||~isfield(m,'codeMap')||...
        ~isfield(m.codeMap,'response')||~any(strcmp(m.opt.format,{'TT','TR','CP'}))||...
        ~strcmp(m.opt.part,'both')||~strcmp(m.opt.penalty,'exclusive')||...
        m.opt.p~=2||m.opt.q~=2||~strcmp(m.opt.transfer,'ridge')
    error('MV:sparseCodes','Expected a full, joint p=q=2 response-code TT, TR or CP model.');
end
o=m.opt;F=m.F;B=F{end}(1:end-1,:);n=size(B,1);r=size(B,2);
if ~isequal(size(Y),[n,size(F{1},1)])||~isreal(Y)||any(Y(:)~=0 & Y(:)~=1)
    error('MV:sparseCodes','Supply the matching training labels in their original order.');
end
Y=full(double(Y));
views=cellfun(@(x)x(:,1:end-1),m.X,'UniformOutput',false);
A=horzcat(views{:});map=m.codeMap;
if isfield(o,'pressCodes')&&o.pressCodes
    if ~isequal(size(pressShift),[n,size(map.response.projection,2)])||...
            ~isnumeric(pressShift)||~isreal(pressShift)||any(~isfinite(pressShift(:)))
        error('MV:sparseCodes','Supply D.warm.pressShift from the same PRESS design.');
    end
    K=mv_response_features(A,map.response,false,pressShift);
elseif isempty(pressShift)
    K=mv_response_features(A,map.response);
else
    error('MV:sparseCodes','A non-PRESS model does not take a shift.');
end
% Uncentered moments include the intercept. For a fixed ridge design these
% determine the normal-equation RHS, the mean code and the fitted transfer.
M=[K,ones(n,1)];d=size(M,2);
originalError=map_error(M,B,o,map);
if ~(originalError<=1e-10)
    error('MV:sparseCodes','These training features and codes do not match the fitted map.');
end
shared=F{end}(end,:);
[S,H,T]=mv_forward(m.X,F,m.shape,B+shared);
E=S-Y;loss=sum(E(:).^2);
penalty=@(x)o.lambda2*sum(sum(abs(x),2).^2);
fixed=o.lambda2*(mlpc_penalty(F{1},o)+mlpc_penalty(shared,o))+...
    o.lambda1*sum(cellfun(@(x)mlpc_penalty(x,o),F(2:end-1)));
start=loss+penalty(B)+fixed;out=m;
info=struct('before',nnz(B),'after',nnz(B),'size',numel(B),'trials',0,...
    'loss',loss,'newLoss',loss,'objective',start,'newObjective',start,...
    'momentError',0,'mapError',originalError,'step',0);
if d>=n||r<2||nnz(B)<=nnz(any(B,2)),return;end
% An orthonormal span improves conditioning. When the design is rank
% deficient QR may enforce extra constraints, which is conservative.
[U,~]=qr(M,0);
rhs=U'*B;
g=mv_grad(E,m.X,F,m.shape,H,T,numel(F));
g=g(1:n,:)+2*o.lambda2*sum(abs(B),2).*sign(B);
g=g-U*(U'*g);
% Keep at least one entry per active row. Favor high-leverage rows to
% stabilize the restricted moment systems. Never add a new nonzero.
[~,col]=max(abs(B),[],2);
protected=false(n,r);protected(sub2ind([n r],(1:n)',col))=true;
[~,idx]=sort(sum(U.^2,2),'descend');protected(idx(1:d),:)=true;
merit=abs(B);merit(protected)=Inf;merit(B==0)=-Inf;
[~,order]=sort(merit,1,'descend');
counts=sum(B~=0,1);prev=-1;
fractions=[.04 .1 .2 .32 .44 .56 .7 .85];
% CP can already have very few entries beyond the independent moments.
% Try progressively smaller deletions, ending at one per eligible column.
if m.shape.cp,fractions=[fractions .92 .96 .98 .99 .995 1];end
for fraction=fractions
    mask=protected;
    for j=1:r
        limit=ceil(fraction*counts(j));
        if m.shape.cp && fraction>.85,limit=min(limit,max(ceil(.85*counts(j)),counts(j)-1));end
        k=min(n,max(ceil(1.4*d),limit));
        mask(order(1:k,j),j)=true;
    end
    mask=mask&(B~=0);
    if nnz(mask)==prev,continue;end
    prev=nnz(mask);
    if prev==nnz(B),break;end
    info.trials=info.trials+1;
    Z=B;P=zeros(n,r);
    for j=1:r
        keep=mask(:,j);
        if nnz(keep)>=counts(j)||nnz(keep)<=d,continue;end
        W=U(keep,:);[R,bad]=chol(W'*W);
        if bad||rcond(R)<1e-5,continue;end
        % Minimum-norm repair of discarded moments and projected negative
        % gradient in the same restricted nullspace, using one factorization.
        b=B(keep,j);v=g(keep,j);
        C=W*(R\(R'\[rhs(:,j)-W'*b,W'*v]));
        Z(~keep,j)=0;Z(keep,j)=b+C(:,1);P(keep,j)=C(:,2)-v;
    end
    if nnz(Z)>=nnz(B),continue;end
    % The scores are linear in B for fixed A,C. Reuse the contractions to
    % evaluate a short line search on the original penalized objective.
    E0=E+readout(T,Z-B,F{1},m.shape);E1=readout(T,P,F{1},m.shape);
    a=sum(E0(:).^2);b=sum(E0(:).*E1(:));c=sum(E1(:).^2);
    best=Inf;step=0;
    for t=(-b/max(c,eps))*(0:.125:1)
        val=a+t*(2*b+t*c)+penalty(Z+t*P);
        if val<best,best=val;step=t;end
    end
    if m.shape.cp && fraction>.85 && best+fixed>=start
        % With small CP products the loss can be nearly flat along P.
        % Include the squared row norm on the current orthant to set a
        % trial scale. Evaluate the exact penalty even after sign changes.
        slope=sum(sign(Z).*P,2);
        linear=b+o.lambda2*sum(sum(abs(Z),2).*slope);
        quad=c+o.lambda2*sum(slope.^2);
        for t=(-linear/max(quad,eps))*[1 .5 .25 .125 .0625]
            val=a+t*(2*b+t*c)+penalty(Z+t*P);
            if val<best,best=val;step=t;end
        end
    end
    if best+fixed>=start,continue;end
    Z=Z+step*P;
    if nnz(Z)>=nnz(B)||~isequal(any(Z,2),any(B,2)),continue;end
    drift=norm(M'*(Z-B),'fro')/max(1,norm(M'*B,'fro'));
    if ~(drift<=1e-10),continue;end
    err=map_error(M,Z,o,map);
    if ~(err<=1e-10),continue;end
    % Verify by a fresh contraction to avoid accepting cancellation errors.
    residual=readout(T,Z+shared,F{1},m.shape)-Y;
    newLoss=sum(residual(:).^2);value=newLoss+penalty(Z)+fixed;
    if ~(value<start),continue;end
    out.F{end}=[Z;shared];out.nonzeros=sum(cellfun(@nnz,out.F));
    info.after=nnz(Z);info.step=step;info.newLoss=newLoss;
    info.newObjective=value;info.momentError=drift;info.mapError=err;
    return
end
end

function err=map_error(M,Z,o,map)
t=mv_code_fit({M},Z,o.codeRidge);
if ~isequal(size(t.W),size(map.W))||~isequal(size(t.bias),size(map.bias))||...
        any(~isfinite(map.W(:)))||any(~isfinite(map.bias(:)))
    err=Inf;return
end
err=max(abs([t.W(:)-map.W(:);t.bias(:)-map.bias(:)]));
end

function S=readout(T,B,A,shape)
% The TT and TR contractions apply each view to all boundary paths.
% CP carries one product per component through all views.
for j=numel(T):-1:1
    if shape.cp
        B=T{j}.*B;
    else
        B=mv_right(T{j},B,shape.o);
    end
end
S=B*A';
end
