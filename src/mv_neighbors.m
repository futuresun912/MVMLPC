function [ids,w] = mv_neighbors(X,Q,k,fast,fuse)
%MV_NEIGHBORS Top k training rows under the product of per-view cosines.
% Rows in each cell must correspond. Zero-norm vectors have cosine zero.
% Rank before clipping. Earlier rows win ties. Zero mass means global only.
% Set fast=false for the full stable sort from the V10 cached predictor.
if nargin<4, fast=true; end
if nargin<5, fuse=false; end
cosine=fast && fuse && exist('mv_cosine_mex','file')==3;
if ~iscell(X)||~iscell(Q)||isempty(X)||numel(X)~=numel(Q)
    error('MVMLPC:neighbors','Supply the same number of training and query views.');
end
validateattributes(k,{'numeric'},{'scalar','integer','finite','positive'});
N=size(X{1},1); nq=size(Q{1},1); V=numel(X);
if N==0, error('MVMLPC:neighbors','At least one training row is required.'); end
k=min(double(k),N);
ids=zeros(nq,k); w=zeros(nq,k); xn=cell(1,V); qn=cell(1,V);
for v=1:V
    x=X{v}; q=Q{v};
    if ~(isnumeric(x)||islogical(x)) || ~(isnumeric(q)||islogical(q)) || ...
            ~isreal(x)||~isreal(q)||~ismatrix(x)||~ismatrix(q)||...
            size(x,1)~=N||size(q,1)~=nq||size(x,2)~=size(q,2)||size(x,2)==0
        error('MVMLPC:neighbors','Unaligned features in view %d.',v);
    end
    X{v}=double(x); Q{v}=double(q);
    xn{v}=sqrt(full(sum(X{v}.^2,2)))';
    qn{v}=sqrt(full(sum(Q{v}.^2,2)));
    if any(~isfinite(xn{v})) || any(~isfinite(qn{v}))
        error('MVMLPC:neighbors','Features must have finite row norms.');
    end
end
batch=max(1,floor(1e6/N));
native=fast && k<=32 && exist('mv_topk_mex','file')==3;
cross=fast && exist('mv_cross_mex','file')==3;
for first=1:batch:nq
    rows=first:min(nq,first+batch-1); m=numel(rows);
    S=ones(m,N);
    for v=1:V
        if cross && issparse(Q{v}) && issparse(X{v})
            dotBlock=mv_cross_mex(Q{v}(rows,:),X{v});
        else
            dotBlock=full(Q{v}(rows,:)*X{v}');
        end
        if cosine
            S=mv_cosine_mex(S,dotBlock,qn{v}(rows),xn{v});
        else
            den=qn{v}(rows)*xn{v}; den(den==0)=Inf;
            S=S.*(dotBlock./den);
            clear den
        end
        clear dotBlock
    end
    if native
        [ix,s]=mv_topk_mex(S,k);
    elseif fast && k<=min(16,N/2)
        % Repeated first maxima are stable even on runtimes without maxk.
        ix=zeros(m,k); s=zeros(m,k);
        for j=1:k
            [s(:,j),ix(:,j)]=max(S,[],2);
            if j<k, S((1:m)'+m*(ix(:,j)-1))=-Inf; end
        end
    else
        [s,ix]=sort(S,2,'descend');
        s=s(:,1:k); ix=ix(:,1:k);
    end
    ids(rows,:)=ix;
    s=max(0,s); total=sum(s,2); total(total==0)=1;
    w(rows,:)=bsxfun(@rdivide,s,total);
end
end
