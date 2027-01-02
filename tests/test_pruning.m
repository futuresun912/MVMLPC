function test_pruning()
% Exercise the public inference path and row support on all factorizations.
state=rng;cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
rng(19,'twister');
A=randn(48,8);B=randn(48,3);Y=double(rand(48,4)>.55);
X={A(1:36,:),B(1:36,:)};Q={A(37:end,:),B(37:end,:)};V=Y(37:end,:);
for fmt={'TT','TR','CP'}
    o=struct('format',fmt{1},'transfer','ridge','maxIter',2,'balance',true);
    m=mvmlpc_train(X,Y(1:36,:),Q,V,o);
    p=mvmlpc_pack(m);
    [z,r]=mvmlpc_prune(p,Q,V);
    [S,H]=mvmlpc_apply(p,Q);[R,G]=mvmlpc_apply(z,Q);
    assert(isequal(H,G)&&max(abs(S(:)-R(:)))<=1e-3);
    assert(mean((R(:)-V(:)).^2)-mean((S(:)-V(:)).^2)<=1e-6);
    a=mlpc_metrics(V,S,H);b=mlpc_metrics(V,R,G);
    assert(a.auc<=b.auc+1e-12&&a.auc_label<=b.auc_label+1e-12);
    assert(isequaln(r.base,a)&&isequaln(r.validation,b));
    assert(r.before==sum(cellfun(@nnz,p.F))&&r.after==sum(cellfun(@nnz,z.F)));
    assert(r.after<=r.before&&r.parameters==sum(cellfun(@numel,p.F)));
    assert(isequaln(rmfield(p,'F'),rmfield(z,'F')));
    for j=1:numel(p.F)
        f=p.F{j};w=z.F{j};
        assert(all(w(:)==0|w(:)==f(:))&&isequal(any(f,2),any(w,2)));
    end
end
caught=false;
try
    mvmlpc_prune(m,Q,V);
catch e
    caught=strcmp(e.identifier,'MV:prune');
end
assert(caught);
% Exact zero sensitivities keep one representative of each active row.
p=struct('X',{{}});
Q={zeros(3,3)};V=[ones(3,1),zeros(3,1)];
[~,p.maps]=mv_prepare(Q,V,'linear');
p.F={eye(2),[2 3;4 5;0 0;.7 .1],1};
p.shape=struct('r',[2 1],'cp',false,'o',1);
p.opt=mv_options(struct('transfer','ridge','mode','linear'));
p.codeMap=struct('W',zeros(3,1),'bias',0);
p.rule=struct('threshold',.5,'atleastone',false);p.gain=1;
[z,r]=mvmlpc_prune(p,Q,V);
assert(r.before-r.after==2&&isequal(z.F{2},[0 3;0 5;0 0;.7 .1]));
% Even a tiny deletion must be rejected if it flips a validation decision.
p.F{2}=[zeros(3,2);.7 1e-5];p.rule.threshold=[.5 1e-5];
[z,r]=mvmlpc_prune(p,Q,V);
assert(isequaln(z,p)&&r.fraction==0&&r.trials==1);
disp('PASS validation-only sparse masks, row protection and no-op fallback');
end
