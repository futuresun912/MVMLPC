function C=mv_pair_scores(Z,basis)
%MV_PAIR_SCORES Sum products of distinct centered view responses per label.
% Updating the partial sum avoids materializing all V*(V-1)/2 pairs.
x=Z{1}*basis.W{1};
C=zeros(size(x));
for v=2:numel(Z)
    y=Z{v}*basis.W{v};
    C=C+x.*y;
    x=x+y;
end
C=C./basis.scale;
end
