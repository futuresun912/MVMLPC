function [p,h]=mvmlpc_train_path(X,Y,Q,V,user,refit,usePairs)
%MVMLPC_TRAIN_PATH Fit and freeze a validation-selected PRESS predictor.
%   [p,h]=mvmlpc_train_path(Xtrain,Ytrain,Xval,Yval,options,false)
%   [scores,decisions]=mvmlpc_infer(p,Xtest)
% Use path_options(name,split,format) for the benchmark settings.
% Set the seventh argument to false to omit the extra pairwise term.
% The optional refit freezes all validation choices before adding Q and V.
if nargin<5,user=struct();end
if nargin<6,refit=false;end
if nargin<7,usePairs=true;end
validateattributes(usePairs,{'logical'},{'scalar'});
validateattributes(refit,{'logical'},{'scalar'});
defaults=struct('transfer','ridge','responseCodes',true,'pressCodes',true,...
    'adaptive',true,'stableCut',true,'gains',[0 128],'tailCoverage',.5,...
    'ridge',2.^(-4:4),'maxIter',4,'fastDesign',true,'fastFit',true,...
    'leanDesign',true,'fastSweep',true);
o=mv_options(merge(defaults,user));
if ~o.pressCodes || ~o.adaptive || ~strcmp(o.part,'both') || o.p~=2 || o.q~=2
    error('MV:path','Use joint p=q=2 PRESS codes with adaptive calibration.');
end
% Apply optional sparsification only after selecting the final code map.
thin=o.sparseCodes;o.sparseCodes=false;
[D,Z]=mv_design(X,Y,Q,o);
[m,h]=mv_fit_cores(D,o);
[p,choice]=mv_path_select(m,D,Z,V,usePairs);
if refit
    first=h;
    clear D Z m
    X=mv_views(X);Q=mv_views(Q);
    A=cellfun(@(x,q)[x;q],X,Q,'UniformOutput',false);
    sample=cellfun(@(x)x(1,:),X,'UniformOutput',false);
    o.codeRidge=choice.codeRidge;
    [D,~]=mv_design(A,[full(double(Y));full(double(V))],sample,o);
    [m,h]=mv_fit_cores(D,o);
    h.initial_fit=first;
end
% Recompute the selected map directly on development rows for a refit.
% The original training trace ends before the optional target adjustment.
if refit || thin
    m.opt.codeRidge=choice.codeRidge;
    [B,H]=mv_path_targets(m);
    B=(1-choice.mix)*B+choice.mix*H;
    m.F{end}(1:end-1,:)=B;
    views=cellfun(@(z)z(:,1:end-1),D.X,'UniformOutput',false);
    [K,response]=mv_response_features(horzcat(views{:}),D.warm,true,D.warm.pressShift);
    m.codeMap=mv_code_fit({[K,ones(size(B,1),1)]},B,choice.codeRidge);
    m.codeMap.response=response;
    m.rule=choice.rule;m.gain=choice.gain;
    if thin
        [m,h.sparsification]=mvmlpc_sparse_codes(m,D.Y,D.warm.pressShift);
    end
    if refit
        p=mvmlpc_compile(m,true,true);
        if choice.pairWeight~=0
            basis=mv_pair_basis(m,D);
            basis.offset=choice.pairOffset;basis.weight=choice.pairWeight;
            p.pairTerm=basis;
        end
    end
end
h.selection=choice;
end

function a=merge(a,b)
if ~isstruct(b)||~isscalar(b),error('MV:options','Expected one options structure.');end
names=fieldnames(b);
for j=1:numel(names),a.(names{j})=b.(names{j});end
end
