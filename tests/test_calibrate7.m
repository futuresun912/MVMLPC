function test_calibrate7()
%TEST_CALIBRATE7 Independent soft threshold reference and refit parity.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(77,'twister');
n=37;d=8;
rule=struct('threshold',.4*ones(1,d),'offset',rand(1,d),'scale',.3+rand(1,d),...
    'atleastone',true,'tail',[.25 inf(1,d-1)]);
V=rand(n,d)>.4;
V(:,2)=false;V(:,3)=true;V(:,6)=false;V(end,6)=true;
S=round(4*randn(n,d))/4;S(:,5)=.5;
out=mv_calibrate7(rule,S,sparse(V));
assert(isequaln(rmfield(rule,'threshold'),rmfield(out,'threshold')));
assert(isequal(out.threshold([2 3 5]),rule.threshold([2 3 5])));
expected=rule.threshold;
for j=1:d
    x=S(:,j);y=V(:,j);p=sum(y);cuts=unique(x);
    if p==0||p==n||numel(cuts)==1,continue;end
    score=zeros(size(cuts));
    for i=1:numel(cuts)
        h=x>=cuts(i);
        score(i)=1.8*sum(h & y)/(sum(h)+.8*p);
    end
    a=exp(16*sqrt(p)*(score-max(score)));
    z=(cuts-rule.offset(j))/rule.scale(j);
    t=sum(z.*a)/sum(a);
    expected(j)=expected(j)+.6*n/(n+256)*(t-expected(j));
end
assert(max(abs(out.threshold-expected))<1e-12);
assert(any(abs(out.threshold-rule.threshold)>1e-6));
perm=randperm(n);
assert(isequaln(out,mv_calibrate7(rule,S(perm,:),V(perm,:))));
assert(isequaln(rule,mv_calibrate7(rule,S(1,:),V(1,:))));
for j=1:d
    one=struct('threshold',rule.threshold(j),'offset',rule.offset(j),'scale',rule.scale(j));
    col=mv_calibrate7(one,S(:,j),V(:,j));
    assert(abs(col.threshold-out.threshold(j))<1e-12);
end
failed=false;
try
    mv_calibrate7(rule,S,2*V);
catch e
    failed=strcmp(e.identifier,'MV:softCalibration');
end
assert(failed);
bad=rule;bad.scale(1)=0;failed=false;
try
    mv_calibrate7(bad,S,V);
catch e
    failed=strcmp(e.identifier,'MV:softRule');
end
assert(failed);
failed=false;
try
    mv_options(struct('adaptive',true,'stableCut',true,'labelShrink',true));
catch e
    failed=strcmp(e.identifier,'MV:stableCut');
end
assert(failed);
X={randn(64,5),randn(64,3)};Q={randn(n,5),randn(n,3)};
Y=double(rand(64,d)>.6);
o=mv_options(struct('adaptive',true,'gains',[0 16],'transfer','ridge',...
    'responseCodes',true,'pressCodes',true,'mode','linear','maxIter',2));
for fmt={'TT','TR','CP'}
    o.format=fmt{1};o.stableCut=false;
    base=mvmlpc_train(X,Y,Q,V,o);
    o.stableCut=true;
    m=mvmlpc_train(X,Y,Q,V,o);
    assert(isequal(m.F,base.F)&&isequal(m.codeMap,base.codeMap)&&m.gain==base.gain);
    [s,h]=mvmlpc_apply(m,Q);
    [t,k]=mvmlpc_infer(mvmlpc_compile(m,true),Q);
    assert(isequal(s,mvmlpc_apply(base,Q))&&max(abs(s(:)-t(:)))<1e-10&&isequal(h,k));
    refit=mvmlpc_refit(X,Y,Q,V,o);
    assert(isequaln(m.rule,refit.rule)&&m.gain==refit.gain);
end
disp('PASS soft calibration by distinct cut, isolated labels, frozen rules and refit.');
end
