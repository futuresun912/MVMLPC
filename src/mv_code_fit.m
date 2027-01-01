function t=mv_code_fit(X,B,reg)
% Fit an affine predictor of the learned local codes, never the gold labels.
% The intercept is unpenalized. reg multiplies the mean feature energy.
% X contains one constant column per view, excised before the solve.
validateattributes(reg,{'numeric'},{'real','finite','scalar','positive'});
z=cellfun(@(x)x(:,1:end-1),X,'UniformOutput',false);
A=horzcat(z{:});[n,d]=size(A);
assert(n==size(B,1)&&n>0&&d>0&&all(isfinite(B(:))));
mu=full(mean(A,1));y=mean(B,1);R=B-y;
% Keep sparse inputs sparse when constructing the centered normal equations.
if d<=n
    G=full(A'*A)-n*(mu'*mu);
else
    G=full(A*A');G=G-mean(G,1);G=G-mean(G,2);
end
G=(G+G')*.5;
lambda=reg*max(trace(G)/d,eps);
if trace(G)<=32*eps*max(1,n*(mu*mu'))
    W=zeros(d,size(B,2));
else
    G(1:size(G,1)+1:end)=G(1:size(G,1)+1:end)+lambda;
    if d<=n
        W=G\(A'*R-mu'*sum(R,1));
    else
        Z=G\R;W=A'*Z-mu'*sum(Z,1);
    end
end
assert(all(isfinite(W(:))));
t=struct('W',W,'bias',y-mu*W,'lambda',lambda);
end
