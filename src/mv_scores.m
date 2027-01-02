function [G,L,b]=mv_scores(m,Z,ids,w)
% Separable reads for paired ablations. No test labels.
n=size(Z{1},1);B=m.F{end};
reuse=isfield(m.opt,'fastPress') && m.opt.fastPress && ~strcmp(m.opt.part,'global');
if reuse
    [G,~,T]=mv_forward(Z,m.F,m.shape,repmat(B(end,:),n,1));
else
    G=mv_forward(Z,m.F,m.shape,repmat(B(end,:),n,1));
end
if strcmp(m.opt.part,'global')
    b=zeros(n,size(B,2));L=zeros(size(G));return
end
if nargin<3,b=mv_codes(m,Z);else,b=mv_codes(m,Z,ids,w);end
if reuse
    % Both boundary readouts use the very same projected tensor cores.
    z=b;
    for v=numel(T):-1:1
        if m.shape.cp,z=T{v}.*z;else,z=mv_right(T{v},z,m.shape.o);end
    end
    L=z*m.F{1}';
else
    L=mv_forward(Z,m.F,m.shape,b);
end
end
