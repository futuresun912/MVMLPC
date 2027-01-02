function [F,h]=mv_optimize(X,Y,F,c,opt)
% Gauss-Seidel descent. The cached and reference paths take identical steps.
% F={A,C1,...,CV,B}. Each row of the last block is an individual,
% except that the last row is the shared model. The B block uses distinct
% local/global step sizes because the shared row sees the sum of n gradients.
n=size(Y,1); m=numel(F); r=c.r;
lam=[opt.lambda2,repmat(opt.lambda1,1,m-2),opt.lambda2];
if strcmp(opt.part,'global'), F{m}(1:n,:)=0;end
if strcmp(opt.part,'local'), F{m}(end,:)=0;end
pen=lam.*cellfun(@(w)mlpc_penalty(w,opt),F);
t0=nan(1,m);
h.objective=zeros(opt.maxIter+1,1); h.steps=zeros(opt.maxIter,m);
h.trials=zeros(opt.maxIter,m);
screen=opt.cache && isfield(opt,'fastFit') && opt.fastFit;
reuse=opt.cache && isfield(opt,'fastSweep') && opt.fastSweep;
native=reuse && exist('mv_sweep','file')==3 && n>=128;
% Resolve the optional proximal kernel once per fit. A rejected
% trial changes only the step, never the type or shape of the block.
proxNative=reuse && ~issparse(lam) && strcmp(opt.penalty,'exclusive') && opt.p==2 && opt.q==2 && ...
    isfield(opt,'fastProx') && isequal(opt.fastProx,true) && ...
    exist('mlpc_prox_v8_mex','file')==3;
h.screened=0;h.reused=0;
for it=1:opt.maxIter
    if reuse && it>1
        % The last accepted trial of each view already computed X{v}*C{v}.
        % Only the B boundary and the cached right products need updating.
        H{end}=F{m}(1:n,:)+F{m}(end,:);
        for v=m-2:-1:1
            if c.cp,H{v}=T{v}.*H{v+1};else,H{v}=mv_right(T{v},H{v+1},c.o);end
        end
        s=H{1}*F{1}';
        h.reused=h.reused+m-2;
    else
        [s,H,T]=mv_forward(X,F,c,F{m}(1:n,:)+F{m}(end,:));
    end
    E=s-Y; f=sum(E(:).^2);
    if it==1, h.objective(1)=f+sum(pen);end
    for j=1:m
        if ~opt.cache && j>1
            [~,H,T]=mv_forward(X,F,c,F{m}(1:n,:)+F{m}(end,:));
        end
        W=F{j}; g=mv_grad(E,X,F,c,H,T,j,native);
        scale=1;
        if j==m
            scale=[ones(n,1);1/n];
            if strcmp(opt.part,'global'),g(1:n,:)=0;end
            if strcmp(opt.part,'local'),g(end,:)=0;end
        end
        if isnan(t0(j))
            step=min(1,max(norm(W,'fro'),1e-2)/max(1e-15,norm(g.*scale,'fro')));
        else
            step=min(1e5,t0(j)*1.35);
        end
        witness=[];
        gram=[];
        if reuse && it==1 && j==1 && size(H{1},2)<=min(512,n)
            % For block A the exact quadratic remainder uses a small Gram.
            gram=H{1}'*H{1};
        end
        direct=proxNative && lam(j)>0 && isa(W,'double') && isa(g,'double') && ...
            isreal(W) && isreal(g) && ~issparse(W) && ~issparse(g);
        for bt=1:48
            tau=step*scale;
            if direct
                Z=mlpc_prox_v8_mex(W-tau.*g,double(lam(j)*tau));
            else
                Z=mlpc_prox(W-tau.*g,W,lam(j)*tau,opt);
            end
            delta=Z-W; proj=delta.^2./tau;
            budget=0.5*sum(proj(:));
            if ~isempty(gram)
                lower=sum(sum((delta*gram).*delta));
                if isfinite(lower) && lower>budget+1e-8*max([1 f budget])
                    h.screened=h.screened+1;step=step/2;continue
                end
            end
            if ~isempty(witness)
                % For the block Jacobian J, the quadratic remainder is
                % ||J*delta||^2. A unit vector v gives the lower bound
                % <J'*v,delta>^2 by Cauchy-Schwarz. Only reject with slack.
                lower=sum(witness(:).*delta(:))^2;
                if isfinite(lower) && lower>budget+1e-8*max([1 f budget])
                    h.screened=h.screened+1;step=step/2;continue
                end
            end
            if opt.cache
                [S,Zv]=trial(X,F,c,H,T,j,Z,n,native);
            else
                temp=F; temp{j}=Z;
                S=mv_forward(X,temp,c,temp{m}(1:n,:)+temp{m}(end,:));
            end
            R=S-Y; f1=sum(R(:).^2);
            % The design is linear in any one block. Test exact curvature.
            if isfinite(f1) && f1<=f+sum(delta(:).*g(:))+budget+eps(max(1,f))*8
                pj=lam(j)*mlpc_penalty(Z,opt);
                if f1+pj<=f+pen(j)
                    F{j}=Z; E=R; f=f1; pen(j)=pj;
                    if opt.cache && j>1 && j<m, T{j-1}=Zv;end
                    h.steps(it,j)=step;
                    break
                end
                if norm(delta,'fro')<=1e-12*max(1,norm(W,'fro')),break;end
            end
            if screen && it==1 && bt==1 && j>1 && j<m
                % The first oversized trial supplies a direction for all
                % smaller steps in this block. mv_grad computes 2*J'*v.
                v=R-E; mag=norm(v,'fro');
                if isfinite(mag) && mag^2>4*budget && mag>1e-8
                    witness=mv_grad(v,X,F,c,H,T,j,native)/(2*mag);
                end
            end
            step=step/2;
        end
        h.trials(it,j)=bt;
        t0(j)=step;
    end
    h.objective(it+1)=f+sum(pen);
    if abs(h.objective(it)-h.objective(it+1))<=opt.tol*max(eps,h.objective(it)), break;end
end
h.objective=h.objective(1:it+1); h.steps=h.steps(1:it,:);h.trials=h.trials(1:it,:);
h.iterations=it;h.relativeChange=abs(diff(h.objective(end-1:end)))/max(eps,h.objective(end-1));
h.zero=cellfun(@(x)1-nnz(x)/numel(x),F);
h.active=cellfun(@(x)mean(any(x~=0,2)),F);
end

function [S,Zv]=trial(X,F,c,H,T,j,Z,n,native)
Zv=[];
if j==1,S=H{1}*Z';return;end
if j==numel(F)
    b=Z(1:n,:)+Z(end,:);
else
    b=H{j}; Zv=full(X{j-1}*Z);
    if ~c.cp, Zv=reshape(Zv,n,c.r(j-1),c.r(j));end
    T{j-1}=Zv;
end
k=min(j-1,numel(X));
if native
    b=mv_sweep(T,b,k,c.o*(~c.cp),0);
else
    for i=k:-1:1
        if c.cp,b=T{i}.*b;else,b=mv_right(T{i},b,c.o);end
    end
end
S=b*F{1}';
end
