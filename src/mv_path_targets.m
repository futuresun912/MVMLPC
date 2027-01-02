function [B,H]=mv_path_targets(m)
%MV_PATH_TARGETS Original codes and an active-coordinate penalty direction.
% Half the squared-L1 subgradient, with zero subgradient on inactive entries.
% Equalize target norms so interpolating the two preserves the gain scale.
B=m.F{end}(1:end-1,:);
H=B;
if strcmp(m.opt.penalty,'exclusive') && m.opt.lambda2>0
    H=sign(B).*sum(abs(B),2);
    mag=norm(H,'fro');
    if mag>0,H=H*(norm(B,'fro')/mag);end
end
% For squared Frobenius the corresponding direction is exactly B.
end
