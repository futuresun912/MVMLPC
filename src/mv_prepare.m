function [Z,maps]=mv_prepare(X,Y,mode,reuse,fast,pivots,cap)
% Fit centering, projection and optional kernel features on training rows.
% mode 'pca' uses 90% train variance, 'lift' adds a two-bandwidth Nystrom map,
% 'image' accepts train-projected PCs, 'linear' accepts raw numeric views.
% Set reuse=false to benchmark the two-pass training transform.
if nargin<4,reuse=true;end
if nargin<5,fast=false;end
if nargin<6,pivots=[];end
if nargin<7,cap=[];end
native=fast&&exist('mv_rbf_mex','file')==3;
[X,n,d]=mv_views(X);
maps=cell(size(X));Z=cell(size(X));
for i=1:numel(X)
    A=X{i};
    m=struct('d',d(i),'kind','dense','center',0,'scale',1,'rms',1,...
        'proj',[],'clip',false,'landmarks',[],'white',[],'offset',[]);
    if strcmp(mode,'press')
        [W,~,m.press]=mlpc_yeast_v5_map(A,struct(),Y);
        m.kind='press';m.rms=norm(W,'fro')/sqrt(n);Z={[W/m.rms,ones(n,1)]};maps={m};
        if numel(X)~=1,error('MV:press','Only the single-view Yeast order is supported.');end
        return
    elseif strcmp(mode,'lift') && issparse(A)
        m.kind='words'; m.idf=log((1+n)./(1+full(sum(A~=0,1))))+1;
        W=mv_transform({A},{m}); B=W{1}(:,1:end-1);
        if d(i)>3000
            % A train-only supervised projection avoids a large dense core.
            K=full(B*B'); K(1:n+1:end)=K(1:n+1:end)+.6;
            m.proj=full(B'*(K\Y));
            B=full(B*m.proj);
        end
    elseif strcmp(mode,'linear')
        B=full(A);
    else
        m.center=full(mean(A,1));
        if strcmp(mode,'lift')
            m.scale=full(std(A,0,1));m.scale(m.scale<1e-10)=1;m.clip=true;
        end
        if strcmp(mode,'pca') && d(i)>n
            % Center implicitly in the dual Gram for wide sparse inputs.
            K=full(A*A'); K=K-mean(K,1); K=K-mean(K,2);
            [U,s]=eig((K+K')/2);[v,idx]=sort(max(0,diag(s)),'descend');
            k=find(cumsum(v)>=.90*sum(v),1); k=max(1,k);
            u=U(:,idx(1:k))./sqrt(max(eps,v(1:k)))';
            m.proj=A'*u-m.center'*sum(u,1);
            B=A*m.proj-m.center*m.proj;
        else
            B=(full(A)-m.center)./m.scale;
            if m.clip,B=max(-5,min(5,B));end
            if strcmp(mode,'pca')||strcmp(mode,'lift')
                [U,s]=eig(B'*B);[v,idx]=sort(max(0,diag(s)),'descend');
                frac=.90;if strcmp(mode,'lift'),frac=.99;end
                k=find(cumsum(v)>=frac*sum(v),1);
                m.proj=U(:,idx(1:k)); B=B*m.proj;
            elseif strcmp(mode,'image')
                k=min(80,d(i)); m.proj=eye(d(i),k);
                B=B(:,1:k);
            end
        end
        m.rms=max(1e-10,norm(B,'fro')/sqrt(n));
        % Match the operation order of the saved transform for PCA.
        if strcmp(mode,'pca') && xor(issparse(A),d(i)>n)
            if issparse(A),B=A*m.proj-m.center*m.proj;
            else,B=(A-m.center)*m.proj;end
        end
        B=B/m.rms;
        if strcmp(mode,'lift')||strcmp(mode,'image')
            limit=512;if strcmp(mode,'image'),limit=96;end
            % Draw the original sample for every view. A budget uses a
            % nested prefix without shifting later views' random streams.
            selected=randperm(n,min(n,limit));
            if ~isempty(cap),selected=selected(1:min(end,cap));end
            R=B(selected,:);
            D=max(0,sum(R.^2,2)+sum(R.^2,2)'-2*(R*R'));
            K=(exp(-D)+exp(-.25*D))*.5;
            % Within a compact ridge fit, rotating the whitened kernel
            % coordinates leaves the linear pivot rows of the QR intact.
            % Narrow linear blocks must keep the original basis.
            if ~isempty(pivots) && fast && size(B,2)>=pivots && ...
                    size(K,1)>=128 && exist('mv_sym_mex','file')==3
                [U,values]=mv_sym_mex((K+K')/2);
            else
                [U,S]=eig((K+K')/2);values=diag(S);
            end
            m.white=U./sqrt(max(1e-5,values))';
            m.landmarks=R;
            if ~isempty(pivots) && fast && exist('mv_lift_mex','file')==3
                W=mv_lift_mex(B,sum(R.^2,2),B*(2*R)')*m.white;
            elseif native
                W=mv_rbf_mex(sum(B.^2,2),sum(R.^2,2),2*(B*R'))*m.white;
            else
                D=max(0,sum(B.^2,2)+sum(R.^2,2)'-2*(B*R'));
                W=(exp(-D)+exp(-.25*D))*.5*m.white;
            end
            m.offset=mean(W,1);
            if reuse,B=[sqrt(.30)*B,sqrt(.70)*(W-m.offset)];end
        end
    end
    maps{i}=m;
    if reuse,Z{i}=[B/sqrt(numel(X)),ones(n,1)];end
end
if ~reuse,Z=mv_transform(X,maps);end
end
