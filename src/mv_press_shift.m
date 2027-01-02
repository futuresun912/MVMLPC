function [shift,h,triangular]=mv_press_shift(A,U,e,lambda,primal,residual,gram)
%MV_PRESS_SHIFT Leave-one-out ridge response minus fitted response.
% The centered feature space, ridge penalty and output basis are fixed.
% Reuse the GCV eigenvectors. Avoid building a dense n-by-n hat matrix.
n=size(A,1);
if n<2,error('MV:pressRows','PRESS transfer needs at least two training rows.');end
% With a tall primal design, leverage is also the squared row norm
% of A/R where R'*R = A'*A + lambda*I. Use a blocked triangular
% solve to avoid a second dense rotation. Do not form an inverse.
triangular=false;
if nargin>6 && primal && ~isempty(gram) && lambda>1e-7*norm(gram,1)
    gram(1:size(gram,1)+1:end)=gram(1:size(gram,1)+1:end)+lambda;
    [R,info]=chol(gram);
    triangular=(info==0);
    clear gram
end
if primal
    weights=1./(e+lambda);
else
    weights=e./(e+lambda);
end
h=zeros(n,1);
for lo=1:1024:n
    rows=lo:min(lo+1023,n);
    if triangular
        part=A(rows,:)/R;
        h(rows)=1/n+sum(part.*part,2);
        continue
    elseif primal
        part=A(rows,:)*U;
    else
        part=U(rows,:);
    end
    h(rows)=1/n+(part.^2)*weights;
end
% The intercept contributes 1/n. At a nearly interpolating point an
% unguarded division could amplify roundoff. Limit the multiplier to 99.
if any(~isfinite(h)),error('MV:pressHat','Nonfinite ridge leverage.');end
h=max(0,min(1,h));
weight=min(h,.99);
shift=-(weight./(1-weight)).*residual;
end
