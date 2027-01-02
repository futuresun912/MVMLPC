function test_infer5()
%TEST_INFER5 Verify tiling and portable fallbacks on the same frozen model.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(5238,'twister');
X={randn(82,97),randn(82,11)};Y=double(rand(82,5)>.56);
slice=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
o=struct('mode','image','transfer','ridge','gains',1,'maxIter',2, ...
    'responseCodes',true,'rank',3);
Q=slice(65:82);
large=slice(65+mod(0:512,18)); % two full tiles and a one-row remainder
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    m=mvmlpc_train(slice(1:46),Y(1:46,:),slice(47:64),Y(47:64,:),o);
    base=mvmlpc_compile(m);
    p=mvmlpc_compile(m,true);
    assert(p.tiled && p.fused && isequal(base,rmfield(p,'tiled')));
    check(base,p,large);
    check(base,p,slice(65));
    check(base,p,{single(Q{1}),sparse(Q{2})});
    m.gain=0;check(mvmlpc_compile(m),mvmlpc_compile(m,true),Q);
end
bad=large;bad{1}(513,97)=NaN;
reject(@()mvmlpc_infer(p,bad),'MV:features');
reject(@()mvmlpc_infer(p,Q(1)),'MV:views');
reject(@()mvmlpc_infer(p,{Q{1},Q{2}(1:end-1,:)}),'MV:features');
reject(@()mvmlpc_infer(p,{Q{1},Q{2}(:,2:end)}),'MV:features');
o.mode='lift';o.format='TT';o.rank=5;
m=mvmlpc_train(slice(1:46),Y(1:46,:),slice(47:64),Y(47:64,:),o);
p=mvmlpc_compile(m,true);
large{1}(5,1)=100;
check(mvmlpc_compile(m),p,large);
o.mode='linear';
r=mvmlpc_train(slice(1:46),Y(1:46,:),slice(47:64),Y(47:64,:),o);
assert(isequal(mvmlpc_compile(r),mvmlpc_compile(r,true)));
native=exist('mv_tile_mex','file')==3;
if native
    % Check map and contraction dimensions even on a direct MEX call.
    z=mv_tile_mex(large,p.maps);
    ref=mv_transform(large,m.maps,true);
    for k=1:numel(z)
        assert(max(abs(z{k}(:)-ref{k}(:)))<1e-10);
    end
    maps=p.maps;maps{1}.norm2=maps{1}.norm2(2:end);
    reject(@()mv_tile_mex(Q,maps),'MV:project');
    reject(@()mv_tile_mex({sparse(Q{1}),Q{2}},p.maps),'MV:features');
    u=mv_codes(p,z);
    reject(@()mv_tile_mex(z,p.F,u,0),'MV:project');
    reject(@()mv_tile_mex(z,p.F,u(1:end-1,:),1),'MV:project');
    reject(@()mv_tile_mex(z,p.F(1:end-1),u,1),'MV:project');
end
fprintf('PASS tile boundaries, strict and fallback paths, BLAS MEX %d.\n',native);
end

function check(a,b,Q)
[s,h]=mvmlpc_infer(a,Q);
[z,g]=mvmlpc_infer(b,Q);
assert(max(abs(s(:)-z(:)))<1e-10 && isequal(h,g));
[s,h]=mvmlpc_infer(a,Q,true);
[z,g]=mvmlpc_infer(b,Q,true);
assert(isequal(s,z) && isequal(h,g));
end

function reject(f,id)
ok=false;
try,result=f();catch err,ok=strcmp(err.identifier,id);end %#ok<NASGU>
assert(ok,'Expected a validation error.');
end
