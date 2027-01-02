function [m,h]=mvmlpc_train(X,Y,Q,V,user)
% Train on aligned cells X and calibrate on a separate validation set Q.
% For single-view use {X}. No test inputs are accepted.
if nargin<5,user=struct();end
o=mv_options(user);
[D,Z]=mv_design(X,Y,Q,o);
[m,h]=mv_train(D,o);
[G,L]=mv_scores(m,Z);
if nargout>1
    [m,h.validation]=mv_validate(m,D.Y,full(double(V)),G,L);
else
    m=mv_validate(m,D.Y,full(double(V)),G,L);
end
end
