function [Z,N,f]=mlpc_yeast_v5_map(X,f,Y)
%MLPC_YEAST_V5_MAP Augment eight kernel views with density and interactions.
% All reference rows, scales and normalizations are learned on train only.
train=nargin>=3;
if train
    [Z,N,f.base]=mlpc_yeast_v4_map(X,struct(),Y);
    f.labels=full(double(Y));
else
    [Z,N]=mlpc_yeast_v4_map(X,f.base);
end

% Locally scaled cosine distances in the second view. Exclude the row
% itself from both the bandwidth and the weighted label average at fit.
n=f.base.n;
U=N(:,80:end)/sqrt(.35);
D=max(0,1-U*f.base.center{2}');
if train,D(1:n+1:end)=Inf;end
k=min(5,n-1);
if exist('OCTAVE_VERSION','builtin') && exist('nth_element','builtin')
    width=nth_element(D,k,2);
elseif exist('mink','builtin') || exist('mink','file')
    width=mink(D,k,2);width=width(:,k);
else
    width=sort(D,2);width=width(:,k);
end
width=max(width,1e-8);
if train,f.width=width;end
D=D./sqrt(width*f.width');
W=exp(-4*(D-min(D,[],2)));
R=(W*f.labels)./sum(W,2);
% The product and sum may round differently, especially for a singleton.
% Enforce exact constant averages before the two standardization stages.
R(:,all(f.labels==1,1))=1;
if train,f.local=stats(R);end
R=standardize(R,f.local);

% Build a bounded second-order expansion of the mean response across
% the eight kernels and the adaptive average. Shrink extreme predictions before forming products.
M=.8*mean(reshape(Z,size(Z,1),f.base.l,8),3)+.2*R;
if train,f.pool=stats(M);end
A=asinh(standardize(M,f.pool));
if train,f.squash=stats(A);end
A=standardize(A,f.squash);
e=exp(-.5*mean(A.^2,2));
[i,j]=find(triu(true(f.base.l)));
P=[e.*A(:,i).*A(:,j),e.*A,e];
if train,f.quad=stats(P);end
Z=[Z,sqrt(2)*R,sqrt(.32)*standardize(P,f.quad)];
end

function s=stats(A)
s.mu=mean(A,1);
s.sd=max(std(A,0,1),1e-8);
end

function Z=standardize(A,s)
Z=(A-s.mu)./s.sd;
end
