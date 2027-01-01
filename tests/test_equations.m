function stats=test_equations()
%TEST_EQUATIONS Independent checks for Eqs. 15-20 on tiny dense tensors.
% Enumerate all feature tuples and explicitly build the maps per individual.
% Includes one view (MLPC), multiple views, unequal ranks, the shared B row,
% CP products, and the two trace paths of TR.
old=rng; cleanup=onCleanup(@()rng(old)); %#ok<NASGU>
rng(26017,'twister');
stats=struct('cases',0,'blocks',0,'entries',0,'optimizerPairs',0,...
    'scoreError',0,'gramError',0,'gradientError',0,'cacheError',0);
for nv=1:3
    n=5; X=cell(1,nv); Y=randn(n,3);
    for j=1:nv
        X{j}=[randn(n,1+mod(j,2)),ones(n,1)];
    end
    for fmt={'TT','TR','CP'}
        ranks=[2 3 2 1]; ranks=ranks(1:nv+1);
        if strcmp(fmt{1},'CP'),ranks(:)=3;end
        opt=mv_options(struct('format',fmt{1},'warm',false,'rank',ranks,...
            'maxIter',4,'tol',0,'fastProx',false));
        [F,c]=mv_start(X,Y,opt,[]);
        [S,H,T]=mv_forward(X,F,c,plus_global(F));
        [reference,basis]=explicit_tensor(X,F,c);
        stats.cases=stats.cases+1;
        stats.scoreError=max(stats.scoreError,relerr(S,reference));
        stats.gramError=max(stats.gramError,relerr(mv_gram(F,c),basis'*basis));
        assert(stats.scoreError<1e-11 && stats.gramError<1e-11);
        for j=1:numel(F)
            g=mv_grad(S-Y,X,F,c,H,T,j);
            % Central differences of the squared loss, including B(end,:).
            % A single block enters linearly, so the loss is quadratic.
            g0=zeros(size(g));
            for i=1:numel(g)
                step=1e-4*max(1,abs(F{j}(i)));
                Fp=F;Fm=F;
                Fp{j}(i)=F{j}(i)+step; Fm{j}(i)=F{j}(i)-step;
                gp=mv_forward(X,Fp,c,plus_global(Fp))-Y;
                gm=mv_forward(X,Fm,c,plus_global(Fm))-Y;
                g0(i)=sum((gp(:)-gm(:)).*(gp(:)+gm(:)))/(2*step);
            end
            stats.blocks=stats.blocks+1;
            stats.entries=stats.entries+numel(g0);
            stats.gradientError=max(stats.gradientError,relerr(g,g0));
            assert(stats.gradientError<1e-8);
        end
        for arm=1:5
            choices=[2 2;2 1;1 2;1 1;2 2];
            opt.p=choices(arm,1);opt.q=choices(arm,2);
            if arm==5,opt.penalty='ridge';end
            opt.cache=true;[A,h]=mv_optimize(X,Y,F,c,opt);
            opt.cache=false;[B,k]=mv_optimize(X,Y,F,c,opt);
            assert(all(isfinite(h.objective))&&all(diff(h.objective)<=0));
            assert(all(isfinite(k.objective))&&all(diff(k.objective)<=0));
            assert(h.objective(end)<h.objective(1));
            errors=[relerr(h.objective,k.objective),cellfun(@relerr,A,B)];
            stats.cacheError=max([stats.cacheError,errors]);
            stats.optimizerPairs=stats.optimizerPairs+1;
            assert(stats.cacheError<1e-10);
        end
    end
end
check_penalties();
fprintf(['PASS equations, %d networks, %d blocks (%d derivatives), %d cache pairs. ',...
    'Worst relative errors scores %.3g, Gram %.3g, derivatives %.3g, cache %.3g.\n'],...
    stats.cases,stats.blocks,stats.entries,stats.optimizerPairs,...
    stats.scoreError,stats.gramError,stats.gradientError,stats.cacheError);
end

function B=plus_global(F)
B=F{end}(1:end-1,:)+F{end}(end,:);
end

function [S,M]=explicit_tensor(X,F,c)
% M stacks the response to every basis tensor of the full input product.
% The first view changes fastest. Rows for a label are adjacent.
n=size(X{1},1); L=size(F{1},1); d=cellfun(@(x)size(x,2),X);
M=zeros(L*prod(d),size(F{end},2));
Phi=ones(n,prod(d));
for v=1:prod(d)
    t=v-1;
    for k=1:numel(X)
        pos=1+mod(t,d(k));t=floor(t/d(k));
        Phi(:,v)=Phi(:,v).*X{k}(:,pos);
        C=F{k+1}(pos,:);
        if c.cp
            D=diag(C);
        else
            D=reshape(C,c.r(k),c.r(k+1));
        end
        if k==1,P=D;else,P=P*D;end
    end
    M((v-1)*L+(1:L),:)=F{1}*kron(eye(c.o),P);
end
W=M*F{end}';
S=zeros(n,L);
for i=1:n
    S(i,:)=Phi(i,:)*reshape(W(:,i)+W(:,end),L,[])';
end
end

function check_penalties()
Z=[0 0 0;1 0 -2;4 -2 3];V=[.1 2 3;-3 2 1;4 2 -1];a=[.1;.2;.3];
for p=1:2
    for q=1:2
        opt=mv_options(struct('p',p,'q',q,'fastProx',false));
        [theta,raw]=mv_selectors(Z,p,q);
        assert(all(theta(:)>=0)&&relerr(theta.*raw,Z)<1e-13);
        assert(relerr(sum(theta.^q,2),ones(size(Z,1),1))<1e-13);
        assert(relerr(sum(abs(raw(:)).^p),mlpc_penalty(Z,opt))<1e-13);
        U=mlpc_prox(V,Z,a,opt);
        if p==2 && q==2
            % Squared row 1-norm has an exact, row-dependent soft threshold.
            expected=sign(V).*max(0,abs(V)-2*a.*sum(abs(U),2));
        elseif p==1
            expected=sign(V).*max(0,abs(V)-a./theta);
        else
            expected=V.*theta.^2./(theta.^2+2*a);
        end
        assert(relerr(U,expected)<1e-12);
        opt.fastProx=true;
        assert(relerr(U,mlpc_prox(V,Z,a,opt))<1e-12);
    end
end
end

function e=relerr(a,b)
assert(isequal(size(a),size(b)));
e=norm(a(:)-b(:))/max(1,norm(b(:)));
end
