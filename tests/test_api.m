function test_api()
s=rng;guard=onCleanup(@()rng(s)); %#ok<NASGU>
rng(9);X={randn(38,10),randn(38,6)}; V={randn(20,10),randn(20,6)};
Y=double(rand(38,5)>.6);B=double(rand(20,5)>.5);
for f={'TT','TR','CP'}
    for mode={'lift','pca','linear'}
        user=struct('format',f{1},'maxIter',3,'mode',mode{1},'balance',true);
        old=rng; [m,h]=mvmlpc_train(X,Y,V,B,user);assert(isequal(old,rng));
        [S,H]=mvmlpc_apply(m,V); [S2,H2,detail]=mvmlpc_apply(m,V);
        assert(isequal(H,H2)&&max(abs(S(:)-S2(:)))<1e-10);
        assert(norm(S-detail.global-m.gain*detail.local,'fro')<1e-9);
        [s1,h1]=mvmlpc_apply(m,cellfun(@(x)x(1,:),V,'UniformOutput',false));
        assert(norm(s1-S(1,:))<1e-9&&isequal(h1,H(1,:)));
        assert(all(diff(h.objective)<=1e-10));
        [m2,~]=mvmlpc_train(X,Y,V,1-B,user);
        assert(isequal(m.F,m2.F)&&isequal(m.maps,m2.maps));
    end
end
% The second fit must preserve decisions chosen before validation enters training.
[m3,h3]=mvmlpc_refit(X,Y,V,B,user);
assert(isequal(m3.rule,m.rule)&&m3.gain==m.gain&&size(m3.F{end},1)==59);
assert(isequal(h3.initial_fit.objective,h.objective)&&all(diff(h3.objective)<=1e-10));
% GCV and duplicated observations, constant columns and sparse features.
p=mvmlpc_train({sparse(ones(20,7))},B,{sparse(ones(20,7))},B,struct('maxIter',2));
P=mvmlpc_apply(p,{sparse(ones(4,7))});assert(all(isfinite(P(:))));
expect_fail(@()mvmlpc_train(X,Y(1:3,:),V,B));
expect_fail(@()mvmlpc_train(X,Y,V,B,struct('weird',5)));
expect_fail(@()mvmlpc_apply(p,{zeros(7,11)}));
expect_fail(@()mvmlpc_train(X,Y,V,B,struct('rank',0)));
A=sprand(20,93,.12);Q=sprand(7,93,.1);
[~,maps]=mv_prepare({A},B,'pca');
a=mv_transform({Q},maps);b=mv_transform({full(Q)},maps);
assert(norm(a{1}-b{1},'fro')<1e-10);
user=struct('mode','pca','warm',false,'rank',[2;3],'maxIter',3);
M=mvmlpc_train({A},B,{Q},B(1:7,:),user);
assert(isequal(M.shape.r,[2 3]));
disp('PASS interface, RNG, batch and validation isolation');
end
function expect_fail(f)
caught=false;try,f();catch,caught=true;end
assert(caught);
end
