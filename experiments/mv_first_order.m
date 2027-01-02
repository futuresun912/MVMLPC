function S=mv_first_order(Z,F,c,B)
%MV_FIRST_ORDER Constant and single-view terms conditional on boundary B.
% Z contains transformed views with an appended intercept. Paths carrying
% two or more nonconstant view factors never enter the recurrence. B may
% still depend on all views. TR keeps each outer path until the label read.
u=B;v=zeros(size(B));n=size(B,1);
for j=numel(Z):-1:1
    C=F{j+1};
    assert(all(Z{j}(:,end)==1));
    x=full(Z{j}(:,1:end-1)*C(1:end-1,:));
    if c.cp
        v=v.*C(end,:)+u.*x;
        u=u.*C(end,:);
    else
        constant=kron(eye(c.o),reshape(C(end,:),c.r(j),c.r(j+1)));
        T=reshape(x,n,c.r(j),c.r(j+1));
        v=v*constant'+mv_right(T,u,c.o);
        u=u*constant';
    end
end
S=(u+v)*F{1}';
end
