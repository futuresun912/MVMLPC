function test_speed4()
%TEST_SPEED4 Check primal/dual GCV, conditioning guards and prediction parity.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(8510,'twister');
native=exist('mv_sym_mex','file')==3;
if native
    for n=[1 4 133]
        Z=randn(n,max(1,n-11));A=Z*Z';A=(A+A')/2;
        [U,e]=mv_sym_mex(A);
        assert(all(diff(e)>=0)&&norm(U'*U-eye(n),'fro')<1e-10);
        assert(norm(U*diag(e)*U'-A,'fro')<1e-10*max(1,norm(A,'fro')));
    end
    for x={[],1i,NaN,single(1),zeros(3,5),sparse(eye(2))}
        caught=false;
        try
            [~,~]=mv_sym_mex(x{1});
        catch err
            caught=strcmp(err.identifier,'MV:sym');
        end
        assert(caught,'Expected the Gram type and shape check to fail.');
    end
end
for trial=1:6
    n=155;
    X={randn(n,72),randn(n,83)};Q={randn(19,72),randn(19,83)};
    Y=double(rand(n,6)>.65);V=double(rand(19,6)>.6);
    o=mv_options(struct('transfer','ridge','maxIter',2,'mode','linear',...
        'adaptive',true,'gains',[0 16],'tailCoverage',.5));
    switch trial
        case 1
            % Primal design with a rank deficient centered Gram.
            X{1}(:,2)=X{1}(:,1);
        case 2
            % Dual design with a dense nonlinear lift.
            o.mode='lift';
        case 3
            o.mode='image';o.rank=3;o.standardizeRank=true;
        case 4
            % Duplicate output columns destabilize the compact QR basis.
            Y(:,2)=Y(:,1);
        case 5
            Y(:,4)=0;
        case 6
            X{1}=randn(n,3)*randn(3,72);
            X{2}=X{2}*diag(logspace(-6,1,83));
    end
    [D,Z]=mv_design(X,Y,Q,o);
    o.fastDesign=true;
    before=rng;
    [F,B]=mv_design(X,Y,Q,o);
    assert(isequal(before,rng));
    assert(D.warm.ridge==F.warm.ridge&&max(abs(D.warm.gcv-F.warm.gcv))<1e-9);
    for j=1:numel(X)
        assert(max(abs(D.X{j}(:)-F.X{j}(:)))<1e-8);
        assert(max(abs(Z{j}(:)-B{j}(:)))<1e-8);
    end
    if trial<=3
        fmts={'TT','TR','CP'};o.format=fmts{trial};
        o.fastDesign=false;m=mvmlpc_train(X,Y,Q,V,o);
        o.fastDesign=true;p=mvmlpc_train(X,Y,Q,V,o);
        T={randn(17,72),randn(17,83)};
        [s,h]=mvmlpc_apply(m,T);
        [r,g]=mvmlpc_apply(p,T);
        assert(max(abs(s(:)-r(:)))<1e-8&&isequal(g,h));
    end
end
fprintf('PASS accelerated design, rank-deficient controls, LAPACK MEX %d.\n',native);
end
