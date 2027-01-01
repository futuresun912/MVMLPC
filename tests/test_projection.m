function test_projection(source,prepared)
%TEST_PROJECTION Optional raw release file and matching prepared split.
% test_projection('pascal07_six_view.mat','data/pascal07_1.mat')
d=[100 1000 512 4096 4096 4096];raw=cell(1,6);
for v=1:6
    raw{v}=zeros(3,d(v),'uint32');raw{v}(1:2,1:2)=[1 3;2 6];
    map.mu{v}=single(ones(1,d(v))*.125);
    map.basis{v}=eye(d(v),2,'single');
end
raw{3}=single(raw{3});raw{3}(1,1)=-1;raw{6}=sparse(double(raw{6}));
q=mv_project_images(raw',map);
for v=[1 2 4 5 6]
    want=sqrt([.25 .75;.25 .75;0 0])-.125;
    assert(isa(q{v},'single')&&norm(double(q{v})-want,'fro')<1e-6);
end
assert(isequal(q{3},raw{3}(:,1:2)-.125));
bad=raw;bad{2}=bad{2}(1,:);reject(bad,map);
bad=raw;bad{6}(1,2)=-1;reject(bad,map);
bad=raw;bad{3}(1,1)=NaN;reject(bad,map);
wrong=map;wrong.basis{6}=wrong.basis{3};reject(raw,wrong);
if nargin>0
    a=load(source,'X');p=load(prepared,'X','perm');
    n=size(a.X{1},1);
    % Exercise both chunk boundaries and test rows in non-original order.
    rows=double(p.perm(end:-1:end-min(n,1025)+1));
    views=cellfun(@(x)x(rows,:),a.X,'UniformOutput',false);clear a
    q=mv_project_images(views,prepared);
    err=0;
    for v=1:6
        delta=abs(q{v}-p.X{v}(rows,:));
        err=max(err,max(delta(:)));
    end
    assert(err<2e-5);
    fprintf('Projection check, %d rows across six views, max error %.3g\n',numel(rows),err);
end
disp('PASS image projection, histogram scaling, Gist and input checks');
end

function reject(raw,map)
caught=false;
try
    mv_project_images(raw,map);
catch e
    caught=any(strcmp(e.identifier,{'MV:imageViews','MV:imageMap'}));
end
assert(caught);
end
