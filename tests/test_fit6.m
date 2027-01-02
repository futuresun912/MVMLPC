function test_fit6()
%TEST_FIT6 Reuse accepted projections, screen A and batch prefix products.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(631,'twister');
n=513;X={randn(n,5),randn(n,4),randn(n,3)};
Y=double(rand(n,6)>.56);
s=mv_options(struct('mode','linear','transfer','ridge','maxIter',3,...
    'fastFit',true,'tol',0,'warm',false));
D=mv_design(X,Y,cellfun(@(x)x(1:13,:),X,'UniformOutput',false),s);
for fmt={'TT','TR','CP'}
    s.format=fmt{1};
    if strcmp(s.format,'CP'),s.rank=9;else,s.rank=[4 3 6 2];end
    for penalty={'exclusive','ridge'}
        s.penalty=penalty{1};
        s.fastSweep=false;[m,h]=mv_train(D,s);
        s.fastSweep=true;[z,r]=mv_train(D,s);
        assert(isequal(m.F,z.F)&&isequal(h.objective,r.objective));
        assert(isequal(h.trials,r.trials)&&isequal(h.steps,r.steps));
        assert(h.reused==0 && r.reused==numel(X)*(r.iterations-1));
        assert(r.screened>=h.screened);
    end
end
s.cache=false;[~,r]=mv_train(D,s);assert(r.reused==0&&r.screened==0);
native=exist('mv_sweep','file')==3;
if native
    % Test guards before entering native loops.
    bad(@()mv_sweep({ones(n,9)},ones(3,9),1,0,0));
    bad(@()mv_sweep({ones(n,3,4)},ones(n,4),2,1,0));
    bad(@()mv_sweep({ones(n,3,4)},ones(n,4),1,1,1));
    bad(@()mv_sweep(ones(n,5),ones(n,2),2));
    bad(@()mv_sweep(ones(n,5),sparse(ones(n,2)),1));
end
fprintf('PASS cached sweeps, nonuniform ranks, tile tails and native prefix %d.\n',native);
end

function bad(f)
caught=false;
try,z=f();catch,caught=true;end %#ok<NASGU>
assert(caught);
end
