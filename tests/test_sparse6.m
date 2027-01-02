function test_sparse6()
%TEST_SPARSE6 Check TR/CP thinning, moments and explicit training scores.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(608,'twister');n=320;
X={randn(n,3),randn(n,5),randn(n,4)};Y=double(rand(n,4)>.6);
Q={randn(21,3),randn(21,5),randn(21,4)};V=double(rand(21,4)>.6);
for fmt={'TR','CP'}
    o=mv_options(struct('mode','linear','format',fmt{1},'rank',3,...
        'transfer','ridge','responseCodes',true,'pressCodes',true,...
        'maxIter',2,'fastFit',true,'adaptive',true,'gains',[0 16]));
    [D,W]=mv_design(X,Y,Q,o);
    m=mv_train(D,o);[g,l]=mv_scores(m,W);
    m=mv_validate(m,Y,V,g,l);
    [s,b]=mvmlpc_sparse_codes(m,Y,D.warm.pressShift);
    o.sparseCodes=true;
    [auto,h]=mvmlpc_train(X,Y,Q,V,o);
    assert(isequal(auto.F,s.F)&&isequal(auto.rule,m.rule)&&auto.gain==m.gain);
    assert(isequaln(h.sparsification,b)&&b.newObjective<=b.objective);
    assert(isequal(mvmlpc_compile(m,true),mvmlpc_compile(auto,true)));
    % Force an overcomplete individual code, one inactive row and pre-existing
    % zeros. Fit the code regressor to these targets before reducing support.
    views=cellfun(@(x)x(:,1:end-1),D.X,'UniformOutput',false);
    K=mv_response_features(horzcat(views{:}),m.codeMap.response,false,D.warm.pressShift);
    M=[K,ones(n,1)];B=randn(n,size(m.F{end},2));
    B(1,:)=0;B(2:9,1)=0;
    m.F{end}(1:n,:)=B;m.nonzeros=sum(cellfun(@nnz,m.F));
    t=mv_code_fit({M},B,o.codeRidge);t.response=m.codeMap.response;m.codeMap=t;
    [s,b]=mvmlpc_sparse_codes(m,Y,D.warm.pressShift);
    Z=s.F{end}(1:n,:);
    assert(b.after<b.before&&b.newObjective<b.objective);
    assert(isequal(any(Z,2),any(B,2))&&~any(Z(B==0)));
    assert(m.nonzeros-s.nonzeros==nnz(B)-nnz(Z));
    assert(isequal(m.F(1:end-1),s.F(1:end-1))&&isequal(m.F{end}(end,:),s.F{end}(end,:)));
    assert(abs(objective(m,Y)-b.objective)<1e-9*max(1,b.objective));
    assert(abs(objective(s,Y)-b.newObjective)<1e-9*max(1,b.newObjective));
    assert(norm(M'*(B-Z),'fro')<=1e-10*max(1,norm(M'*B,'fro')));
    [a,u]=mvmlpc_apply(m,Q);[c,v]=mvmlpc_apply(s,Q);
    assert(isequal(a,c)&&isequal(u,v));
    t=mv_code_fit({M},Z,o.codeRidge);t.response=m.codeMap.response;s.codeMap=t;
    assert(norm(mvmlpc_apply(s,Q)-a,'fro')<1e-9);
    % No moment-preserving deletion can be assumed on a tiny fit.
    tiny=cellfun(@(x)x(1:25,:),X,'UniformOutput',false);
    [~,h]=mvmlpc_train(tiny,Y(1:25,:),Q,V,o);
    b=h.sparsification;assert(b.before==b.after&&b.objective==b.newObjective);
end
disp('PASS TR and CP sparse codes, explicit contraction, moments and inference');
end

function value=objective(m,Y)
% Form one transfer matrix per sample from the left, independently of
% mv_forward and the cached right contractions used by the sparse solver.
F=m.F;r=m.shape.r;S=zeros(size(Y));
for i=1:size(Y,1)
    T=F{1};
    for j=1:numel(m.X)
        v=m.X{j}(i,:)*F{j+1};
        if m.shape.cp
            T=T*diag(v);
        else
            T=T*kron(eye(m.shape.o),reshape(v,r(j),r(j+1)));
        end
    end
    S(i,:)=(F{end}(i,:)+F{end}(end,:))*T';
end
pen=cellfun(@(f)sum(sum(abs(f),2).^2),F);
value=sum((S(:)-Y(:)).^2)+m.opt.lambda1*sum(pen(2:end-1))+m.opt.lambda2*sum(pen([1 end]));
end
