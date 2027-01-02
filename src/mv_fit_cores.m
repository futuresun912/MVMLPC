function [m,h]=mv_fit_cores(D,o)
% Fit trainable TT, TR or CP cores to an existing design.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(o.seed,'twister');
[F,c]=mv_start(D.X,D.Y,o,D.warm);
[F,h]=mv_optimize(D.X,D.Y,F,c,o);
m=struct('X',{D.X},'maps',{D.maps},'F',{F},'shape',c,'opt',o,'gain',1,...
    'gram',[],'parameters',sum(cellfun(@numel,F)),...
    'nonzeros',sum(cellfun(@nnz,F)),'rule',[]);
m.dense=size(D.Y,2)*(size(D.Y,1)+1)*prod(cellfun(@(z)size(z,2),D.X));
end
