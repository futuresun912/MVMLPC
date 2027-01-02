function test_solver_speed()
%TEST_SOLVER_SPEED Compare the accelerated path against independent calls.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(741,'twister');
n=259;X={randn(n,5),randn(n,3)};
Y=double(rand(n,4)>.6);
o=mv_options(struct('mode','linear','transfer','ridge','maxIter',2, ...
    'fastFit',true,'tol',0,'warm',false));
D=mv_design(X,Y,cellfun(@(x)x(1:9,:),X,'UniformOutput',false),o);
% Check a short final tile, a singleton bond and both scalar and row steps.
% Each case uses the same initial factors for both solver calls.
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    if strcmp(o.format,'CP'),o.rank=5;else,o.rank=[3 5 1];end
    [F,c]=mv_start(D.X,D.Y,o,D.warm);
    for setting=1:5
        trial=o;
        switch setting
            case 2,trial.fastProx=false;
            case 3,trial.p=1;
            case 4,trial.lambda1=0;
            case 5,trial.lambda2=0;
        end
        trial.fastSweep=false;
        [a,ha]=mv_optimize(D.X,D.Y,F,c,trial);
        trial.fastSweep=true;
        [b,hb]=mv_optimize(D.X,D.Y,F,c,trial);
        assert(isequal(a,b) && isequal(ha.objective,hb.objective));
        assert(isequal(ha.trials,hb.trials) && isequal(ha.steps,hb.steps));
    end
end
fprintf('PASS cached proximal dispatch and TT/TR/CP solver parity.\n');
end
