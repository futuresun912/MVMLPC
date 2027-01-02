function test_infer7()
%TEST_INFER7 Dense PRESS batch parity, vector tails and portable fallbacks.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(797,'twister');
X={randn(86,90),randn(86,9)};
Y=double(rand(86,5)>.52);
slice=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
o=struct('mode','image','transfer','ridge','rank',3,'maxIter',2,'gains',1, ...
    'responseCodes',true,'pressCodes',true);
Q=slice(69:86);
native=exist('mv_batch_mex','file')==3;
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    m=mvmlpc_train(slice(1:51),Y(1:51,:),slice(52:68),Y(52:68,:),o);
    tiles=mvmlpc_compile(m,true);
    p=mvmlpc_compile(mvmlpc_pack(m),true,true);
    assert(p.batch && isequaln(tiles,rmfield(p,'batch')));
    for n=[1 4 255 256 257 514]
        views=slice(69+mod(0:n-1,18));
        check7(tiles,p,views);
    end
    check7(tiles,p,{single(Q{1}),sparse(Q{2})});
    check7(tiles,p,Q(:));
    if native
        [z,u]=mv_batch_mex(Q,p.maps,p.codeMap,p.gain,p.F{end});
        ref=p.F{end}+p.gain*mv_codes(p,z);
        assert(max(abs(u(:)-ref(:)))<1e-10);
    end
    m.gain=0;
    assert(isequaln(mvmlpc_compile(m,true),mvmlpc_compile(m,true,true)));
end
if native
    bad=Q;bad{1}(end,end)=Inf;
    reject7(bad,p,'MV:features');
    reject7(Q(1),p,'MV:views');
    bad=p;bad.codeMap.W=bad.codeMap.W(2:end,:);
    reject7(Q,bad,'MV:project');
    bad=p;bad.codeMap.response.projection=bad.codeMap.response.projection(:,2:end);
    reject7(Q,bad,'MV:project');
    bad=p;bad.codeMap.response.scale=0;
    reject7(Q,bad,'MV:project');
    bad=p;bad.codeMap.response.anchors=sparse(bad.codeMap.response.anchors);
    reject7(Q,bad,'MV:project');
end
o.mode='lift';o.format='TT';
m=mvmlpc_train(slice(1:51),Y(1:51,:),slice(52:68),Y(52:68,:),o);
Q{2}(2,4)=-85;
check7(mvmlpc_compile(m,true),mvmlpc_compile(m,true,true),Q);
o.pressCodes=false;
m=mvmlpc_train(slice(1:51),Y(1:51,:),slice(52:68),Y(52:68,:),o);
assert(isequaln(mvmlpc_compile(m,true),mvmlpc_compile(m,true,true)));
fprintf('PASS PRESS batch code transfer, tile tails, portable fallbacks, batch MEX %d.\n',native);
end

function check7(tiles,p,X)
[r,y]=mvmlpc_infer(tiles,X);
[s,h]=mvmlpc_infer(p,X);
assert(max(abs(r(:)-s(:)))<1e-10 && isequal(y,h));
[r,y]=mvmlpc_infer(tiles,X,true);
[s,h]=mvmlpc_infer(p,X,true);
assert(isequal(r,s) && isequal(y,h));
end

function reject7(Q,p,id)
ok=false;
try
    [z,u]=mv_batch_mex(Q,p.maps,p.codeMap,p.gain,p.F{end}); %#ok<ASGLU>
catch err
    ok=strcmp(err.identifier,id);
end
assert(ok,'Expected a batch validation error.');
end
