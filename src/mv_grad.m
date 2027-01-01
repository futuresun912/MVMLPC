function g=mv_grad(E,X,F,c,H,T,j)
% Gradient of sum of squared errors in a single core.
n=size(E,1);
if j==1, g=2*E'*H{1};return;end
D=2*E*F{1};
for v=1:j-2
    if c.cp
        D=D.*T{v};
    elseif c.o<=2 && numel(T{v})>4096 && exist('mv_chain_mex','file')==3
        D=mv_chain_mex(T{v},D,true);
    else
        D=reshape(sum(bsxfun(@times,T{v},reshape(D,n,c.r(v),1,c.o)),2),n,[]);
    end
end
if j==numel(F)
    g=[D;sum(D,1)];return
end
if c.cp
    d=D.*H{j};
else
    d=sum(bsxfun(@times,reshape(D,n,c.r(j-1),1,c.o),reshape(H{j},n,1,c.r(j),c.o)),4);
end
g=full(X{j-1}'*reshape(d,n,[]));
end
