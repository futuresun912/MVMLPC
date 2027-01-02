function test_code_path()
%TEST_CODE_PATH Compare each map with a separate affine ridge fit.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(8161,'twister');
grid=[.1;.001;.3;.001;.01];
for dims={[43 7],[8 21],[14 14],[23 1],[1 4]}
    n=dims{1}(1);d=dims{1}(2);
    K=randn(n,d);B=randn(n,31)+2;
    check(K,B,grid);
    check(K-mean(K,1),B(:,1),.05);
    check(K+1e5,B,grid');
    check(ones(n,d),B,grid);
    check(zeros(n,d),B,.1);
    K(:,end)=K(:,1);
    check(K,B,grid);
    check(K,ones(n,2),grid);
end
% A separate, explicitly centered solve checks intercept and scaling.
K=randn(17,28)+3;B=randn(17,6)-5;
maps=mv_code_path(K,B,grid);
X=K-mean(K,1);Y=B-mean(B,1);
for j=1:numel(grid)
    lambda=grid(j)*sum(X(:).^2)/size(X,2);
    W=(X'*X+lambda*eye(size(X,2)))\(X'*Y);
    compare(K*maps{j}.W+maps{j}.bias,X*W+mean(B,1));
end
for g={[],0,[-1 .2],[.01 NaN],Inf,1i,ones(2)}
    rejects(@()mv_code_path(K,B,g{1}));
end
rejects(@()mv_code_path(K(2:end,:),B,grid));
rejects(@()mv_code_path(K,NaN(size(B)),grid));
rejects(@()mv_code_path(Inf(size(K)),B,grid));
rejects(@()mv_code_path(sparse(K),B,grid));
rejects(@()mv_code_path(K,[],grid));
disp('PASS shared ridge path, centered and dual solves, offsets and degenerate features.');
end

function check(K,B,grid)
maps=mv_code_path(K,B,grid);
assert(isequal(size(maps),[1 numel(grid)]));
for j=1:numel(grid)
    ref=mv_code_fit({[K ones(size(K,1),1)]},B,grid(j));
    compare(maps{j}.W,ref.W);
    compare(maps{j}.bias,ref.bias);
    compare(maps{j}.lambda,ref.lambda);
end
end

function compare(x,y)
assert(isequal(size(x),size(y)) && norm(x-y,'fro')<=1e-10*max(1,norm(y,'fro')));
end

function rejects(f)
failed=false;
try
    f();
catch
    failed=true;
end
assert(failed);
end
