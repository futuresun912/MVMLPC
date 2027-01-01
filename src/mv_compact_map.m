function m=mv_compact_map(m,J)
% Fold the Nyström whitening into the final thin projection once per fit.
% The linear and kernel blocks of J act on different input coordinates.
m.reduce=J;
if ~isempty(m.landmarks) && size(J,2)<size(m.white,2)
    width=size(m.landmarks,2);
    kernel=J(width+1:end,:);
    m.white=m.white*kernel;
    m.offset=m.offset*kernel;
    m.fused=true;
end
end
