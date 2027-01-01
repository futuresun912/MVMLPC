function test_codes()
% Compare the primal and dual solvers against a centered augmented system.
state=rng;c=onCleanup(@()rng(state)); %#ok<NASGU>
rng(813,'twister');
for n=[1 7 42]
    for d=[4 17]
        A=randn(n,d)+1.5;B=randn(n,4);
        for sparseInput=0:1
            X=[A ones(n,1)];if sparseInput,X=sparse(X);end
            t=mv_code_fit({X},B,.1);
            W=[A-mean(A,1);sqrt(t.lambda)*eye(d)]\[B-mean(B,1);zeros(d,4)];
            assert(norm(t.W-W,'fro')<1e-9);
            assert(norm(mean(A,1)*t.W+t.bias-mean(B,1))<1e-10);
        end
    end
end
t=mv_code_fit({ones(42,4)},B,.1);assert(~any(t.W(:)));
Y=double(rand(60,4)>.55);A=randn(60,10);B=randn(60,5);
tr={A(1:36,:),B(1:36,:)};va={A(37:48,:),B(37:48,:)};te={A(49:end,:),B(49:end,:)};
for fmt={'TT','TR','CP'}
    o=struct('format',fmt{1},'transfer','ridge','balance',true,'maxIter',3,'gains',[0 .5 1]);
    m=mvmlpc_train(tr,Y(1:36,:),va,Y(37:48,:),o);
    other=mvmlpc_train(tr,Y(1:36,:),va,1-Y(37:48,:),o);
    assert(isequal(m.codeMap,other.codeMap)&&isequal(m.F,other.F));
    [s,h]=mvmlpc_apply(m,te);
    p=mvmlpc_pack(m);assert(isempty(p.X)&&size(p.F{end},1)==1);
    [z,g,parts]=mvmlpc_apply(p,te);
    assert(norm(z-s,'fro')<1e-10&&isequal(g,h));
    assert(norm(s-parts.global-m.gain*parts.local,'fro')<1e-10);
    first=mvmlpc_apply(p,{te{1}(1,:),te{2}(1,:)});
    assert(norm(first-s(1,:))<1e-10);
    r=mvmlpc_refit(tr,Y(1:36,:),va,Y(37:48,:),o);
    assert(isequal(m.rule,r.rule)&&m.gain==r.gain);
    assert(isequal(mvmlpc_apply(r,te),mvmlpc_apply(mvmlpc_pack(r),te)));
    o.transfer='weber';
    w=mvmlpc_train(tr,Y(1:36,:),va,Y(37:48,:),o);
    assert(isequaln(w,mvmlpc_pack(w))&&isequal(w.F,m.F));
    o.part='global';
    u=mvmlpc_train(tr,Y(1:36,:),va,Y(37:48,:),o);
    assert(isequal(mvmlpc_apply(u,te),mvmlpc_apply(mvmlpc_pack(u),te)));
end
disp('PASS sample code regression, validation isolation and packed models');
end
