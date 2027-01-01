function G=mv_gram(F,c)
% Frobenius inner product of implicit coefficient tensors as a B-space gram.
G=F{1}'*F{1};
for v=1:numel(F)-2
    C=F{v+1};
    if c.cp
        G=G.*(C'*C);
    else
        a=c.r(v); b=c.r(v+1); d=size(C,1);
        D=reshape(permute(reshape(C,d,a,b),[2 1 3]),a,[]);
        % The boundary index survives the network. Keep cross terms.
        next=zeros(b*c.o);
        for i=0:c.o-1
            for j=0:i
                M=G(i*a+(1:a),j*a+(1:a))*D;
                z=reshape(D,a*d,b)'*reshape(M,a*d,b);
                next(i*b+(1:b),j*b+(1:b))=z;
                next(j*b+(1:b),i*b+(1:b))=z';
            end
        end
        G=next;
    end
end
G=(G+G')/2;
end
