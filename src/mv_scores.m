function [G,L,b]=mv_scores(m,Z,ids,w)
% Separable reads for paired ablations. No test labels.
n=size(Z{1},1);B=m.F{end};
G=mv_forward(Z,m.F,m.shape,repmat(B(end,:),n,1));
if strcmp(m.opt.part,'global')
    b=zeros(n,size(B,2));L=zeros(size(G));return
end
if nargin<3,b=mv_codes(m,Z);else,b=mv_codes(m,Z,ids,w);end
L=mv_forward(Z,m.F,m.shape,b);
end
