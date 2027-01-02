function test_shrink6()
%TEST_SHRINK6 Per-label threshold shrinkage on validation rows only.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(93,'twister');
Y=double(rand(60,6)>.45);Y(:,1)=1;
V=[1 1 0 1 1 1;0 0 0 1 1 0;0 1 0 1 0 0;1 0 0 1 0 1;0 0 0 1 1 0;0 1 0 1 0 0];
G=[.9 .9 .7 .8 .5 .8;.9 .9 .4 .1 .5 .8;.9 .9 .3 .2 .5 .6;...
    .7 .5 .8 .5 .5 .4;.3 .3 .2 .4 .5 .2;.2 .2 .1 .7 .5 .1];
L=zeros(size(G));
m.opt=mv_options(struct('adaptive',true,'tailCoverage',.5,'gains',[0 16]));
base=mv_adaptive(m,Y,V,G,L);
m.opt.labelShrink=true;
q=mv_adaptive(m,Y,V,G,L);
slow=mv_adaptive(m,Y,V,G,L,false);
assert(isequaln(q.rule,slow.rule)&&base.gain==q.gain);
assert(isequaln(rmfield(q.rule,'threshold'),rmfield(base.rule,'threshold')));
% Explicit search over distinct cuts works for tied scores in any order.
for j=1:size(V,2)
    target=base.rule.threshold(j);
    z=G(:,j);truth=V(:,j);
    if any(truth) && any(~truth) && max(z)>min(z)
        best=-1;
        for cut=sort(unique(z),'descend')'
            h=z>=cut;
            value=2*sum(h.*truth)/(sum(truth)+sum(h));
            if value>best
                w=.5*numel(z)/(numel(z)+256);
                target=base.rule.threshold(j)+w*((cut-q.rule.offset(j))/q.rule.scale(j)-base.rule.threshold(j));
                best=value;
            end
        end
    end
    assert(abs(q.rule.threshold(j)-target)<1e-12);
end
assert(any(abs(q.rule.threshold-base.rule.threshold)>1e-8));
for id={6:-1:1,1:6}
    k=id{1};
    a=mv_adaptive(m,Y,V(k,:),G(k,:),L(k,:));
    assert(max(abs(a.rule.threshold-q.rule.threshold))<1e-12);
end
z=mv_adaptive(m,Y,V(1,:),G(1,:),L(1,:));
assert(all(isfinite(z.rule.threshold))&&numel(unique(z.rule.threshold))==1);
z=mv_adaptive(m,Y(:,1),V(:,1),G(:,1),L(:,1));
assert(isscalar(z.rule.threshold)&&isfinite(z.rule.threshold));
% The selected cuts remain fixed on refit. Scoring and deployment agree.
X={randn(size(Y,1),4),randn(size(Y,1),6)};Q={randn(6,4),randn(6,6)};
o=m.opt;o.mode='linear';o.maxIter=2;o.transfer='ridge';
o.responseCodes=true;o.pressCodes=true;
for fmt={'TT','TR','CP'}
    o.format=fmt{1};o.labelShrink=false;
    a=mvmlpc_train(X,Y,Q,V,o);
    o.labelShrink=true;
    b=mvmlpc_train(X,Y,Q,V,o);
    assert(isequal(a.F,b.F)&&isequal(a.codeMap,b.codeMap)&&a.gain==b.gain);
    [s,h]=mvmlpc_apply(b,Q);
    [t,k]=mvmlpc_infer(mvmlpc_compile(b,true),Q);
    assert(isequal(s,mvmlpc_apply(a,Q))&&max(abs(s(:)-t(:)))<1e-10&&isequal(h,k));
    c=mvmlpc_refit(X,Y,Q,V,o);assert(isequaln(b.rule,c.rule)&&b.gain==c.gain);
end
disp('PASS shrinkage, tied and absent labels, unchanged scores and frozen rules.');
end
