function maps=mv_code_path(K,B,grid)
%MV_CODE_PATH Fit affine code maps for several relative ridge strengths.
% K is a dense feature matrix without an intercept. Each column of B is
% one target coordinate. The returned row cell follows grid in input order.
% As in mv_code_fit, penalize the slopes only. Share the centered normal
% equations across candidates, keeping one direct solve per strength.
validateattributes(K,{'numeric'},{'real','finite','2d','nonempty','nonsparse'});
validateattributes(B,{'numeric'},{'real','finite','2d','nonempty','nonsparse'});
validateattributes(grid,{'numeric'},{'real','finite','vector','nonempty','positive'});
[n,d]=size(K);
if size(B,1)~=n,error('MV:codePath','The feature and code row counts must match.');end
K=double(K);B=double(B);grid=double(grid(:)');
mu=mean(K,1);y=mean(B,1);R=B-y;
if d<=n
    G=K'*K-n*(mu'*mu);
    rhs=K'*R-mu'*sum(R,1);
else
    G=K*K';G=G-mean(G,1);G=G-mean(G,2);
    rhs=R;
end
G=(G+G')*.5;
energy=trace(G);scale=max(energy/d,eps);
offset=max(1,n*(mu*mu'));
% A nearly constant or badly offset design can lose precision in the
% centering subtraction. Keep the scalar routine's degeneracy handling.
fallback=energy<=sqrt(eps)*offset || ~isfinite(energy);
idx=1:size(G,1)+1:numel(G);
maps=cell(1,numel(grid));
for j=1:numel(grid)
    lambda=grid(j)*scale;
    if ~fallback && isfinite(lambda) && lambda>32*eps*energy
        H=G;H(idx)=H(idx)+lambda;
        W=H\rhs;
        if d>n,W=K'*W-mu'*sum(W,1);end
        bias=y-mu*W;
        if all(isfinite(W(:))) && all(isfinite(bias))
            maps{j}=struct('W',W,'bias',bias,'lambda',lambda);
            continue
        end
    end
    maps{j}=mv_code_fit({[K,ones(n,1)]},B,grid(j));
end
end
