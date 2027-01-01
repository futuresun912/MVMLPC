function [local,steps]=mv_weber(B,M,ids,w,fast)
%MV_WEBER Weighted geometric medians of local coefficients in a PSD metric.
% The distances are induced by the full predictor without materializing it.
% Each query stops independently. Zero mass gives zero local coefficients.
% Set fast=false for the cached MATLAB V10 batch reference.
if nargin<5, fast=true; end
[n,k]=size(ids); r=size(B,2);
if ~ismatrix(B)||~ismatrix(ids)||~isequal(size(M),[r,r])||~isequal(size(w),[n k])||...
        k<1||r<1||~isreal(M)||~isreal(B)||~isreal(ids)||~isreal(w)||...
        any(~isfinite(M(:)))||any(~isfinite(B(:)))||any(~isfinite(w(:)))||...
        any(w(:)<0)||any(ids(:)~=fix(ids(:)))||any(ids(:)<1)||any(ids(:)>size(B,1))
    error('MVMLPC:weber','Invalid coefficients, metric, indices or weights.');
end
B=full(double(B)); M=full(double(M)); ids=full(double(ids)); w=full(double(w));
[U,D]=eig((M+M')/2);
R=U*diag(sqrt(max(0,diag(D))));
local=zeros(n,r); steps=zeros(n,1);
if n==0, return; end
% The public routine accepts unnormalized weights as well.
total=sum(w,2);
if any(~isfinite(total)), error('MVMLPC:weber','Weight sum must be finite.'); end
rescale=total>0 & abs(total-1)>8*eps;
if any(rescale), w(rescale,:)=bsxfun(@rdivide,w(rescale,:),total(rescale)); end
if fast && exist('mv_weber_mex','file')==3
    [local,steps]=mv_weber_mex(B,B*R,ids,w);
    return
end
batch=max(1,floor(1e6/(k*r)));
for first=1:batch:n
    rows=first:min(n,first+batch-1);
    [local(rows,:),steps(rows)]=batch_weber(B,ids(rows,:),w(rows,:),R);
end
end

function [M,steps] = batch_weber(B,ids,w,R)
% Independent stopping for every row, including zero-mass and vertex hits.
[n,k] = size(ids); r = size(B,2);
P = reshape(B(ids(:),:),n,k,r);
W = reshape(B(ids(:),:)*R,n,k,r);
M = reshape(sum(bsxfun(@times,P,w),2),n,r);
scale = max(realmin,max(sqrt(sum(W.^2,3)),[],2));
active = any(w,2);steps = zeros(n,1);
if k<=10
    for j = 1:k
        I = find(active & w(:,j)>0);
        if isempty(I), continue; end
        E = bsxfun(@minus,W(I,:,:),W(I,j,:));
        d = sqrt(sum(E.^2,3));
        hit = bsxfun(@le,d,1e-12*scale(I));
        d(hit) = Inf;
        force = reshape(sum(bsxfun(@times,E,w(I,:)./d),2),numel(I),r);
        stop = all(hit,2) | sqrt(sum(force.^2,2))<=sum(w(I,:).*hit,2)+1e-12;
        J = I(stop);
        if ~isempty(J)
            M(J,:) = B(ids(J,j),:);
            active(J) = false;
        end
    end
end
for it = 1:200
    I = find(active); if isempty(I), break; end
    steps(I) = it;
    E = bsxfun(@minus,W(I,:,:),reshape(M(I,:)*R,numel(I),1,r));
    d = sqrt(sum(E.^2,3));
    hit = bsxfun(@le,d,1e-12*scale(I));
    d(hit) = Inf;
    a = w(I,:)./d;
    G = reshape(sum(bsxfun(@times,E,a),2),numel(I),r);
    force = sqrt(sum(G.^2,2)); mass = sum(w(I,:).*hit,2);
    moving = force>mass+1e-12;
    active(I(~moving)) = false;
    J = I(moving); if isempty(J), break; end
    a = a(moving,:);
    target = reshape(sum(bsxfun(@times,P(J,:,:),a),2),numel(J),r);
    target = bsxfun(@rdivide,target,sum(a,2));
    change = bsxfun(@times,target-M(J,:),1-mass(moving)./force(moving));
    M(J,:) = M(J,:)+change;
    active(J) = sqrt(sum((change*R).^2,2))>1e-10*scale(J);
end
end
