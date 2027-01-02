function test_predict_fast()
%TEST_PREDICT_FAST Check rolling readout with and without optional kernels.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(981,'twister');
X={randn(75,11),randn(75,7),randn(75,5)};
Y=double(rand(75,4)>.55);
ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
A=ix(1:45);B=ix(46:60);Q=ix(61:75);
for fmt={'TT','TR','CP'}
    for method={'ridge','weber'}
        opt=struct('format',fmt{1},'transfer',method{1},'maxIter',2,'balance',true);
        m=mvmlpc_train(A,Y(1:45,:),B,Y(46:60,:),opt);
        check(m,Q);
        p=mvmlpc_pack(m);
        check(p,Q);check(p,ix(75));
    end
end
% Heterogeneous TT/TR ranks, global/local paths, and sparse features.
A{2}=sparse(A{2});B{2}=sparse(B{2});Q{2}=sparse(Q{2});
for part={'local','global'}
    opt=struct('format','TR','part',part{1},'maxIter',2,'warm',false,'rank',[1 3 2 1]);
    m=mvmlpc_train(A,Y(1:45,:),B,Y(46:60,:),opt);
    check(mvmlpc_pack(m),Q);
end
% Identity column selection for image maps, including the width-one case.
% A modified projection must fall through to the general multiplication.
images={randn(48,95),randn(48,1)};
[~,maps]=mv_prepare(images,Y(1:48,:),'image');
for edit=[false true]
    if edit,maps{1}.proj(91,2)=.7;end
    a=mv_transform(images,maps);b=mv_transform(images,maps,true);
    for i=1:2,assert(norm(a{i}-b{i},'fro')<1e-10);end
end
% Stable ties, negative products, zero norm and a single training sample.
for n=[1 6]
    A={[-1;0;1;-1;-1;1],sparse([-1;1;1;-1;1;-1])};
    A=cellfun(@(z)z(1:n,:),A,'UniformOutput',false);
    Q={[1;0;-1],sparse([1;1;1])};
    [i,w]=mv_neighbors(A,Q,7,false);
    [j,v]=mv_neighbors(A,Q,7,true,true);
    assert(isequal(i,j)&&max(abs(w(:)-v(:)))<1e-12);
end
if exist('mv_rbf_mex','file')==3
    bad(@()mv_rbf_mex(1,ones(2,1),ones(2)),'MV:rbf');
    bad(@()mv_rbf_mex(sparse(1),1,1),'MV:rbf');
end
if exist('mv_cosine_mex','file')==3
    bad(@()mv_cosine_mex(1,ones(2),1,1),'MV:cos');
    bad(@()mv_cosine_mex(1,1,single(1),1),'MV:cos');
end
fprintf('PASS streamed predictions, RBF MEX %d, cosine MEX %d.\n',...
    exist('mv_rbf_mex','file')==3,exist('mv_cosine_mex','file')==3);
end

function check(m,Q)
[s,h]=mvmlpc_apply(m,Q);
for fast=[false true]
    [z,g]=mvmlpc_predict_fast(m,Q,fast);
    assert(max(abs(z(:)-s(:)))<1e-10 && isequal(g,h));
end
assert(max(max(abs(mvmlpc_predict_fast(m,Q)-s)))<1e-10);
end

function bad(f,id)
ok=false;
try,value=f();catch e,ok=strcmp(e.identifier,id);end %#ok<NASGU>
assert(ok,'Expected invalid MEX inputs to be rejected.');
end
