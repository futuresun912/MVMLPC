function test_preparation()
%TEST_PREPARATION Exercise cached fits and thin query maps without datasets.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(48,'twister');
Y=double(rand(45,5)>.6);
dense={randn(45,12),randn(45,71)};
sparseViews={sprand(45,16,.22),sprand(45,62,.12)};
checks={dense,'pca';sparseViews,'pca';dense,'lift';sparseViews,'lift'; ...
    dense,'linear';sparseViews,'linear';{sprand(45,3017,.004)},'lift';...
    {ones(45,5),randn(45,83)},'image'};
for i=1:size(checks,1)
    X=checks{i,1};mode=checks{i,2};
    rng(23,'twister');[Z,M]=mv_prepare(X,Y,mode);
    rng(23,'twister');[Z0,M0]=mv_prepare(X,Y,mode,false);
    assert(isequal(M,M0));
    check(Z,Z0);
    query=cellfun(@(a)a(1:11,:),X,'UniformOutput',false);
    for v=1:numel(X)
        d=size(Z{v},2)-1;
        [J,~]=qr(randn(d,min(d,5)),0);
        M0{v}.reduce=J;
        M{v}=mv_compact_map(M{v},J);
        if ~isempty(M{v}.landmarks)
            assert(M{v}.fused && size(M{v}.white,2)==size(J,2));
        end
    end
    check(mv_transform(query,M),mv_transform(query,M0));
    batch=mv_transform(query,M);
    sample=cellfun(@(a)a(1,:),query,'UniformOutput',false);
    check(mv_transform(sample,M),cellfun(@(a)a(1,:),batch,'UniformOutput',false));
end
disp('PASS training projection reuse and compact Nyström transfer');
end

function check(A,B)
for i=1:numel(A)
    assert(isequal(size(A{i}),size(B{i})));
    assert(max(abs(A{i}(:)-B{i}(:)))<1e-9 && all(A{i}(:,end)==1));
end
end
