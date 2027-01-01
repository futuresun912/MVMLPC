function U=mlpc_prox(V,Z,a,o)
% Row-wise proximal map. a = step * lambda can be a vector of row scales.
if all(a==0), U=V; return; end
if strcmp(o.penalty,'ridge')
    U=bsxfun(@rdivide,V,1+2*a);
elseif o.p==2 && o.q==2
    % Exact threshold of the squared l1 norm. Monotone active-set updates.
    if isfield(o,'fastProx') && isequal(o.fastProx,true) && ...
            isa(V,'double') && isreal(V) && ~issparse(V) && ~issparse(a) && ...
            exist('mlpc_prox_v8_mex','file')==3
        U=mlpc_prox_v8_mex(V,double(a));
        return
    end
    v=abs(V);
    t=(2*a./(1+2*a*size(V,2))).*sum(v,2);
    for k=1:size(V,2)
        active=bsxfun(@gt,v,t);
        t2=(2*a./(1+2*a.*sum(active,2))).*sum(v.*active,2);
        if all(abs(t2-t)<=8*eps(max(1,t2))), t=t2; break; end
        t=t2;
    end
    U=sign(V).*max(0,bsxfun(@minus,v,t));
else
    % Fixed-selector majorization for p or q equal to 1. A zero selector
    % fixes that coordinate. For an all-zero row choose uniform selectors.
    s=o.p*o.q/(o.p+o.q);
    T=abs(Z).^s; empty=sum(T,2)==0; T(empty,:)=1;
    T=bsxfun(@rdivide,T,sum(T,2)).^(o.p/o.q);
    if o.p==1
        U=sign(V).*max(0,abs(V)-bsxfun(@rdivide,a,max(realmin,T)));
    else
        U=V.*T./bsxfun(@plus,T,2*a);
    end
    U(T==0)=0;
end
end
