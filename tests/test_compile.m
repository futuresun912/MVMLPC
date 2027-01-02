function test_compile()
%TEST_COMPILE Validate frozen maps, strict tie handling and packed inference.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(4607,'twister');
X={randn(80,95),randn(80,11)};
Y=double(rand(80,5)>.6);
ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
Q=ix(65:80);
o=struct('transfer','ridge','maxIter',2,'gains',1,'mode','lift');
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    m=mvmlpc_train(ix(1:48),Y(1:48,:),ix(49:64),Y(49:64,:),o);
    p=mvmlpc_compile(m);
    assert(p.fused && ~isfield(p,'X') && isequal(p,mvmlpc_compile(mvmlpc_pack(m))));
    check(m,p,Q);
    check(m,p,ix(65));
    check(m,p,{sparse(Q{1}),single(Q{2})});
    m.gain=0;p=mvmlpc_compile(m);
    assert(~isfield(p,'codeMap'));check(m,p,Q);
end
o.mode='image';o.format='TT';o.part='global';
m=mvmlpc_train(ix(1:48),Y(1:48,:),ix(49:64),Y(49:64,:),o);
p=mvmlpc_compile(m);assert(p.fused && isempty(p.maps{1}.proj));
assert(numel(p.maps{1}.center)==80 && size(p.maps{1}.reduce,1)==80);
check(m,p,Q);
% The compiler may discard trailing PC columns, but invalid inputs must
% still be rejected, including bad values in those discarded columns.
badQ=Q;badQ{1}(3,end)=NaN;
reject(@()mvmlpc_infer(p,badQ),'MV:features');
reject(@()mvmlpc_infer(p,Q(1)),'MV:views');
reject(@()mvmlpc_infer(m,Q),'MV:infer');
% Perturbing an identity projection must inhibit the shortcut.
m.maps{1}.proj(95,1)=.4;p=mvmlpc_compile(m);
assert(~isempty(p.maps{1}.proj));check(m,p,Q);
% Non-kernel maps fall back to standard query projection.
o.part='both';o.mode='linear';
m=mvmlpc_train(ix(1:48),Y(1:48,:),ix(49:64),Y(49:64,:),o);
p=mvmlpc_compile(m);assert(~p.fused);check(m,p,Q);
o.transfer='weber';
m=mvmlpc_train(ix(1:48),Y(1:48,:),ix(49:64),Y(49:64,:),o);
reject(@()mvmlpc_compile(m),'MV:compile');
if exist('mv_lift_mex','file')==3
    B=[0;1;3;1e4];R=[1;2];K=mv_lift_mex(B,R.^2,2*B*R');
    D=(B-R').^2;
    assert(norm(K-.5*(exp(-D)+exp(-.25*D)),'fro')<1e-14);
    reject(@()mv_lift_mex(B,R.^2,zeros(2,2)),'MV:lift');
    reject(@()mv_lift_mex(sparse(B),R.^2,2*B*R'),'MV:lift');
end
fprintf('PASS frozen ridge and global models, one-exp MEX %d.\n',exist('mv_lift_mex','file')==3);
end

function check(m,p,Q)
[s,h]=mvmlpc_predict_fast(m,Q);
for strict=[false true]
    [z,g]=mvmlpc_infer(p,Q,strict);
    assert(max(abs(s(:)-z(:)))<1e-10 && isequal(h,g));
end
% Probe an exact threshold tie on the first label in the strict path.
p.rule=struct('threshold',s(1,:),'atleastone',false);
[~,g]=mvmlpc_infer(p,Q,true);
assert(all(g(1,:)));
end

function reject(f,id)
ok=false;
try,result=f();catch e,ok=strcmp(e.identifier,id);end %#ok<NASGU>
assert(ok,'Expected a validation error.');
end
