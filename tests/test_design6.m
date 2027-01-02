function test_design6()
%TEST_DESIGN6 Guard compact whitening, PRESS correction and shared designs.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(624,'twister');
n=172;nv=37;
for mode={'lift','image','linear','sparse','constant'}
    X={randn(n,34),randn(n,5)};
    Q={randn(nv,34),randn(nv,5)};
    Y=double(rand(n,6)>.51);V=double(rand(nv,6)>.4);
    kind=mode{1};
    if strcmp(kind,'sparse')
        kind='lift';X{1}=sparse(X{1});Q{1}=sparse(Q{1});
    elseif strcmp(kind,'constant')
        kind='lift';Y(:)=1;
    end
    o=mv_options(struct('mode',kind,'rank',4,'maxIter',2,'fastDesign',true,...
        'adaptive',true,'transfer','ridge','responseCodes',true,...
        'pressCodes',true,'standardizeRank',true,'gains',[0 16]));
    [D,A]=mv_design(X,Y,Q,o);o.leanDesign=true;
    before=rng;[P,B]=mv_design(X,Y,Q,o);assert(isequal(before,rng));
    assert(D.warm.ridge==P.warm.ridge);
    close(D.warm.gcv,P.warm.gcv);
    close(D.warm.leverage,P.warm.leverage);
    close(D.warm.pressShift,P.warm.pressShift);
    for i=1:2
        close(D.X{i},P.X{i});close(A{i},B{i});
    end
    other=mv_design(X,Y,cellfun(@(x)x(1,:),Q,'UniformOutput',false),o);
    assert(isequaln(P,other));
end
X={randn(151,9),randn(151,8)};Q={randn(34,9),randn(34,8)};
Y=double(rand(151,4)>.57);V=double(rand(34,4)>.57);
o=mv_options(struct('mode','linear','adaptive',true,'labelShrink',true,...
    'fastFit',true,'fastSweep',true,'leanDesign',true,'maxIter',2,...
    'transfer','ridge','responseCodes',true,'pressCodes',true,'gains',[0 16]));
for refit=[false true]
    before=rng;
    [allModels,allHistories]=mvmlpc_train_formats(X,Y,Q,V,o,refit);
    assert(isequal(before,rng));
    train=@mvmlpc_train;if refit,train=@mvmlpc_refit;end
    for fmt={'TT','TR','CP'}
        key=fmt{1};o.format=key;
        [m,h]=train(X,Y,Q,V,o);
        assert(isequaln(m,allModels.(key))&&isequaln(h,allHistories.(key)));
    end
end
disp('PASS compact design guards, training isolation and three-format API');
end

function close(x,y)
assert(isequal(size(x),size(y))&&max(abs(x(:)-y(:)))<1e-8);
end
