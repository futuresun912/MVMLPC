function test_adaptive()
%TEST_ADAPTIVE Bounds, pooled margins, rank scaling and validation isolation.
s=rng;guard=onCleanup(@()rng(s)); %#ok<NASGU>
rng(73,'twister');
m.opt=mv_options(struct('adaptive',true,'gains',[0 16],'tailCoverage',.5));
Y=double(rand(48,5)>.67);V=double(rand(19,5)>.65);
G=randn(size(V));L=.02*randn(size(V));
for a=[-1 0 1.25 32]
    base=V-a*L;
    q=mv_adaptive(m,Y,V,base,L);
    p=mv_adaptive(m,Y,V,base,L,false);
    assert(abs(q.gain-max(0,min(16,a)))<1e-12);
    assert(isequaln(q.rule,p.rule)&&isequal(q.gain,p.gain));
end
z=mv_adaptive(m,Y,V,G,0*L);assert(z.gain==0);
m.opt.gains=0;z=mv_validate(m,Y,V,V-L,L);assert(z.gain==0);
m.opt.part='global';z=mv_validate(m,Y,V,G,0*L);assert(z.gain==1);
% Rare labels may supplement, but never replace, forced decisions.
rule=struct('threshold',[.8 .8],'tail',[Inf .1],'atleastone',true);
assert(isequal(mlpc_decide([.5 .11;.9 .09],rule),logical([1 1;1 0])));
m.opt.part='both';m.opt.gains=[0 16];
z=mv_adaptive(m,Y,V,zeros(size(V)),zeros(size(V)));
assert(~isfield(z.rule,'tail'));
% Compare the standardized rank-k initializer with an explicit ridge fit.
X={randn(48,3),randn(48,4)};Q={randn(19,3),randn(19,4)};
o=m.opt;o.mode='linear';o.rank=2;o.standardizeRank=true;o.ridge=.7;
o.maxIter=2;o.transfer='ridge';o.compact=false;
D=mv_design(X,Y,Q,o);
A=[D.X{1}(:,1:end-1),D.X{2}(:,1:end-1)];A=A-mean(A,1);
mu=mean(Y,1);scale=sqrt(.01+mu.*(1-mu));
fit=A*((A'*A+o.ridge*eye(size(A,2)))\(A'*(Y-mu)));
[U,S,P]=svd(fit./scale,'econ');
ref=(U(:,1:2)*S(1:2,1:2)*P(:,1:2)').*scale+mu;
w=D.warm;actual=(D.X{1}*w.W{1}+D.X{2}*w.W{2})*w.U'+w.mu;
assert(norm(ref-actual,'fro')<1e-10);
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    a=mvmlpc_train(X,Y,Q,V,o);
    b=mvmlpc_train(X,Y,Q,1-V,o);
    assert(isequal(a.F,b.F)&&isequal(a.maps,b.maps)&&isequal(a.codeMap,b.codeMap));
    p=mvmlpc_pack(a);[v,h]=mvmlpc_predict_fast(p,Q);
    [u,k]=mvmlpc_apply(a,Q);assert(norm(v-u,'fro')<1e-10&&isequal(h,k));
    r=mvmlpc_refit(X,Y,Q,V,o);
    assert(r.gain==a.gain&&isequal(r.rule,a.rule));
end
disp('PASS bounded gain, pooled thresholds, rare-label ties and rank scaling');
end
