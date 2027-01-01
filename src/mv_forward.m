function [S,H,T]=mv_forward(X,F,c,B)
% Coefficients for each boundary index are contiguous within a row.
% Each inner TR slice is shared by the c.o paths. TT has c.o=1.
n=size(B,1); V=numel(X); r=c.r; H=cell(1,V+1); H{end}=B; T=cell(1,V);
for i=V:-1:1
    T{i}=full(X{i}*F{i+1});
    if c.cp
        H{i}=T{i}.*H{i+1};
    else
        T{i}=reshape(T{i},n,r(i),r(i+1));
        H{i}=mv_right(T{i},H{i+1},c.o);
    end
end
S=H{1}*F{1}';
end
