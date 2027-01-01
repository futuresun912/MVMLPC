function [Z,N,f]=mlpc_yeast_v4_map(X,f,Y,fastMedian)
%MLPC_YEAST_V4_MAP Cross-fit supervised channels from two feature views.
% X columns follow MULAN yeast order. Training rows omit their own label in
% each kernel regression. Centers and bandwidths depend only on features.
% The optional fourth argument disables median selection when false.
if nargin<4,fastMedian=true;end
train=nargin>=3;
if size(X,2)~=103 || ~isreal(X) || any(~isfinite(nonzeros(X)))
    error('MLPC:yeast','Expected 103 finite features per row in Yeast order.');
end
X=full(double(X)); a=unit(X(:,1:79)); b=unit(X(:,80:end));
N=[sqrt(.65)*a,sqrt(.35)*b];
views={a,b,unit(diff(a,1,2)),unit(a(:,2:end)+a(:,1:end-1))};
if train
    f.center=views; f.n=size(X,1); f.l=size(Y,2); f.reg=.2;
    if f.n<3 || size(Y,1)~=f.n || f.l<4 || any(Y(:)~=0 & Y(:)~=1)
        error('MLPC:yeast','Expected aligned binary train labels.');
    end
    Y=full(double(Y));
    mu=(sum(Y,1)-Y)/(f.n-1);
    constant=all(Y==1,1) | all(Y==0,1);
end
Z=zeros(size(X,1),f.l*8);
for i=1:8
    if i<=4
        D=l1(views{i},f.center{i},train);
        if train,f.width(i)=max(1e-10,median_distance(D,fastMedian));end
        K=exp(-(4+(i<3))*D/f.width(i));
        if i==1,U=K;elseif i==2,W=K;end
    elseif i==5
        K=.65*U+.35*W;
        clear U W
    elseif i==6
        G=a*f.center{1}'-1;K=exp(6*G);
    elseif i==7
        H=b*f.center{2}'-1;K=exp(6*H);
    else
        K=exp(4*G+2*H);
    end
    ids=(i-1)*f.l+(1:f.l);
    if train
        % diag(inv(K + reg I)) via row norms of inverse Cholesky.
        R=chol(K+f.reg*eye(f.n));
        B=R\(R'\[Y ones(f.n,1)]);
        d=sum(inv(R).^2,2); % Exact inverse triangular row norms for PRESS.
        Z(:,ids)=Y-mu-(B(:,1:end-1)-B(:,end).*mu)./d;
        f.dual{i}=B(:,1:end-1)-B(:,end)*mean(Y,1);
        % A centered constant target is identically zero, also under PRESS.
        if any(constant)
            Z(:,ids(constant))=0;
            f.dual{i}(:,constant)=0;
        end
    else
        Z(:,ids)=K*f.dual{i};
    end
end
if train,f.scale=max(std(Z,0,1),1e-8);end
Z=Z./f.scale;
Z=Z./max(1e-5,std(Z,0,2)).^.3;
if train
    f.mean=mean(Z,1);f.sd=max(1e-8,std(Z,0,1));
end
Z=(Z-f.mean)./f.sd;
end

function X=unit(X)
X=X./max(1e-12,sqrt(sum(X.^2,2)));
end

function D=l1(A,B,train)
% Enable the optional local build only when its directory is on the path.
% Never invoke a same-named file elsewhere on the MATLAB search path.
if exist('mlpc_yeast_l1_mex','file')==3
    root=fileparts(fileparts(mfilename('fullpath')));
    expected=fullfile(root,'src',['mlpc_yeast_l1_mex.' mexext]);
    if strcmp(which('mlpc_yeast_l1_mex'),expected)
        if train,D=mlpc_yeast_l1_mex(A);else,D=mlpc_yeast_l1_mex(A,B);end
        return
    end
end
D=zeros(size(A,1),size(B,1));
for i=1:48:size(A,1)
    ids=i:min(i+47,size(A,1)); b=size(B,1);
    if train,b=ids(end);end
    t=zeros(numel(ids),b);
    for k=1:size(A,2)
        t=t+abs(A(ids,k)-B(1:b,k)');
    end
    D(ids,1:b)=t;
    if train,D(1:b,ids)=t';end
end
end

function m=median_distance(D,fastMedian)
% Octave 9 sorts the full matrix for median. Only the middle ranks matter.
if fastMedian && exist('OCTAVE_VERSION','builtin') && exist('nth_element','builtin')
    r=(numel(D)+1)/2;
    m=mean(nth_element(D(:),floor(r):ceil(r)));
else
    m=median(D(:));
end
end
