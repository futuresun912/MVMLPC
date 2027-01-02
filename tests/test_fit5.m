function test_fit5()
%TEST_FIT5 Check screened candidates against full backtracking paths.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(722,'twister');
X={randn(104,9),randn(104,8),randn(104,11)};
Y=double(rand(104,6)>.6);
take=@(ii)cellfun(@(x)x(ii,:),X,'UniformOutput',false);
I=1:80;J=81:104;
o=mv_options(struct('mode','linear','transfer','ridge','maxIter',3,'tol',0));
D=mv_design(take(I),Y(I,:),take(J),o);
total=0;
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    before=total;
    for arm={'both','global','local'}
        o.part=arm{1};
        for penalty={'exclusive','ridge'}
            o.penalty=penalty{1};
            o.fastFit=false;[m,h]=mv_train(D,o);
            o.fastFit=true;[z,r]=mv_train(D,o);
            assert(isequal(m.F,z.F)&&isequal(h.objective,r.objective));
            assert(isequal(h.trials,r.trials)&&isequal(h.steps,r.steps));
            assert(h.screened==0&&r.screened<=sum(r.trials(:)-1));
            total=total+r.screened;
        end
    end
    assert(total>before);
end
% Without the contraction cache the opt-in switch is inert.
o.cache=false;[~,h]=mv_train(D,o);assert(h.screened==0);
% Zero gradient, no direction to screen.
o.cache=true;o.part='both';o.format='TT';
[F,c]=mv_start(D.X,D.Y,o,D.warm);
F=cellfun(@(w)zeros(size(w)),F,'UniformOutput',false);
[z,h]=mv_optimize(D.X,zeros(size(D.Y)),F,c,o);
assert(isequal(F,z)&&h.screened==0&&all(h.objective==0));
fprintf('PASS backtracking parity in all formats, %d screened trials.\n',total);
end
