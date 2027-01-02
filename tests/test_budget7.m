function test_budget7()
%TEST_BUDGET7 Nested feature budgets, leverage, calibration and deployment.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(7001,'twister');
% Cross a tile boundary. Use collinear columns and compare to direct solves.
A=randn(1049,15);A(:,end)=A(:,1);A=A-mean(A,1);
G=A'*A;[U,E]=eig(G);e=max(diag(E),0);r=randn(size(A,1),3);
[s,h,fast]=mv_press_shift(A,U,e,.8,true,r,G);
assert(fast);
[ref,v]=mv_press_shift(A,U,e,.8,true,r);
close7(s,ref);close7(h,v);
close7(h,1/size(A,1)+sum((A/(G+.8*eye(size(G)))).*A,2));
[~,~,fast]=mv_press_shift(A,U,e,1e-9,true,r,G);assert(~fast);
[~,~,fast]=mv_press_shift(A,U,e,.8,true,r,-2*G);assert(~fast);
for opt={struct('landmarkLimit',0),struct('landmarkLimit',NaN), ...
        struct('landmarkLimit',1.5),struct('stableCut',true), ...
        struct('stableCut',true,'labelShrink',true,'adaptive',true)}
    caught=false;
    try
        mv_options(opt{1});
    catch
        caught=true;
    end
    assert(caught);
end
n=205;X={randn(n,7),randn(n,10)};Q={randn(23,7),randn(23,10)};
Y=double(rand(n,4)>.5);V=double(rand(23,4)>.5);
o=mv_options(struct('seed',41101,'transfer','ridge','balance',true,...
    'gains',[0 16],'ridge',2.^(-4:4),'adaptive',true,'tailCoverage',.5,...
    'fastDesign',true,'responseCodes',true,'pressCodes',true,'fastFit',true,...
    'leanDesign',true,'fastSweep',true,'stableCut',true));
o.maxIter=2;o.mode='image';
a=mv_design(X,Y,Q,o);
o.landmarkLimit=1000;
assert(isequaln(a,mv_design(X,Y,Q,o)));
o.landmarkLimit=21;
[b,z]=mv_design(X,Y,Q,o);
o.fastPress=true;
before=rng;[c,w]=mv_design(X,Y,Q,o);assert(isequal(before,rng));
for j=1:2
    assert(isequal(a.maps{j}.landmarks(1:21,:),c.maps{j}.landmarks));
    close7(b.X{j},c.X{j});close7(z{j},w{j});
end
close7(b.warm.pressShift,c.warm.pressShift);
% The feature budget must survive the numerical fallback on constant targets.
d=mv_design(X,ones(size(Y)),Q,o);
assert(all(cellfun(@(m)size(m.landmarks,1)==21,d.maps)));
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    m=mvmlpc_train(X,Y,Q,V,o);
    [traced,h]=mvmlpc_train(X,Y,Q,V,o);
    assert(isequaln(m,traced)&&isfield(h.validation,'auc'));
    [g,l,u]=mv_scores(m,w);
    old=m;old.opt.fastPress=false;
    [g0,l0,u0]=mv_scores(old,w);
    assert(isequal(g0,g)&&isequal(l0,l)&&isequal(u0,u));
    t=mvmlpc_refit(X,Y,Q,V,o);
    assert(isequaln(t.rule,m.rule)&&isequal(t.gain,m.gain));
    p=mvmlpc_compile(m,true,true);
    [scores,H]=mvmlpc_infer(p,Q);
    [ref,B]=mvmlpc_apply(m,Q);
    close7(scores,ref);assert(isequal(H,B));
end
o.mode='linear';o.maxIter=1;
for refit=[true false]
    models=mvmlpc_train_formats(X,Y,Q,V,o,refit);
    [traced,h]=mvmlpc_train_formats(X,Y,Q,V,o,refit);
    assert(isequaln(models,traced));
    if refit,h=h.TT.initial_fit;else,h=h.TT;end
    assert(isfield(h.validation,'auc'));
end
disp('PASS nested landmarks, triangular leverage and frozen V7 calibration.');
end

function close7(x,y)
assert(isequal(size(x),size(y)) && max(abs(x(:)-y(:)))<1e-10);
end
