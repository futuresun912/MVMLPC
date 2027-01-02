function [models,history]=mvmlpc_train_formats(X,Y,Q,V,user,refit)
%MVMLPC_TRAIN_FORMATS Train TT, TR and CP with one design per training set.
%   [models,history] = mvmlpc_train_formats(X,Y,Q,V,options,refit)
% All options except format are shared. The three calibrations are separate.
% With refit=true recalibrate only on the initial split, then freeze each
% gain and rule when fitting a new design on both sets of labeled rows.
if nargin<5,user=struct();end
if nargin<6,refit=false;end
validateattributes(refit,{'logical'},{'scalar'});
o=mv_options(user);
[D,Z]=mv_design(X,Y,Q,o);
models=struct();history=struct();
for tag={'TT','TR','CP'}
    key=tag{1};o.format=key;
    [m,h]=mv_train(D,o);
    [G,L]=mv_scores(m,Z);
    if nargout>1
        [m,h.validation]=mv_validate(m,D.Y,full(double(V)),G,L);
    else
        m=mv_validate(m,D.Y,full(double(V)),G,L);
    end
    if refit
        models.(key)=struct('rule',m.rule,'gain',m.gain);
    else
        models.(key)=m;
    end
    history.(key)=h;
end
if refit
    clear D Z m
    X=mv_views(X);Q=mv_views(Q);
    A=cellfun(@(x,y)[x;y],X,Q,'UniformOutput',false);
    sample=cellfun(@(x)x(1,:),X,'UniformOutput',false);
    [D,~]=mv_design(A,[full(double(Y));full(double(V))],sample,o);
    for tag={'TT','TR','CP'}
        key=tag{1};o.format=key;
        [m,h]=mv_train(D,o);
        m.rule=models.(key).rule;m.gain=models.(key).gain;
        h.initial_fit=history.(key);
        models.(key)=m;history.(key)=h;
    end
end
end
