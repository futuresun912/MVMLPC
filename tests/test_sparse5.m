function test_sparse5()
%TEST_SPARSE5 Ridge moment preservation, objective descent and no-op cases.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(43,'twister');n=210;
X={randn(n,9),randn(n,6)};Y=double(rand(n,4)>.67);
Q={randn(25,9),randn(25,6)};V=double(rand(25,4)>.67);
o=mv_options(struct('mode','linear','format','TT','transfer','ridge',...
    'responseCodes',true,'maxIter',2,'adaptive',true,'gains',[0 16]));
[m,h]=mvmlpc_train(X,Y,Q,V,o);
[s,b]=mvmlpc_sparse_codes(m,Y);
assert(b.after<b.before&&b.newObjective<b.objective);
assert(abs(b.objective-h.objective(end))<1e-9);
assert(isequaln(rmfield(m,{'F','nonzeros'}),rmfield(s,{'F','nonzeros'})));
assert(isequal(m.F(1:end-1),s.F(1:end-1))&&isequal(m.F{end}(end,:),s.F{end}(end,:)));
assert(m.nonzeros-s.nonzeros==b.before-b.after);
assert(isequal(any(m.F{end},2),any(s.F{end},2))&&~any(s.F{end}(m.F{end}==0)));
% The training-data support never depends on calibration labels or gain.
uncalibrated=m;uncalibrated.rule=[];uncalibrated.gain=0;
z=mvmlpc_sparse_codes(uncalibrated,Y);
assert(isequal(s.F,z.F));
% Independent full-core objective using the production block penalties.
L=[o.lambda2,o.lambda1,o.lambda1,o.lambda2];
Z=s.F{end}(1:n,:);S=mv_forward(s.X,s.F,s.shape,Z+s.F{end}(end,:));
obj=sum((S(:)-Y(:)).^2)+sum(L.*cellfun(@(a)mlpc_penalty(a,o),s.F));
assert(abs(obj-b.newObjective)<1e-9);
x=cellfun(@(v)v(:,1:end-1),s.X,'UniformOutput',false);
K=mv_response_features(horzcat(x{:}),s.codeMap.response);
M=[K ones(n,1)];B=m.F{end}(1:n,:);
assert(norm(M'*(Z-B),'fro')<=1e-10*max(1,norm(M'*B,'fro')));
t=mv_code_fit({M},Z,o.codeRidge);
assert(max(abs([t.W(:)-m.codeMap.W(:);t.bias(:)-m.codeMap.bias(:)]))<=1e-10);
[a,d]=mvmlpc_apply(m,Q);[c,e]=mvmlpc_apply(s,Q);
assert(isequal(a,c)&&isequal(d,e));
% A fresh map fitted to the compressed codes has the same predictions.
t.response=s.codeMap.response;s.codeMap=t;
assert(norm(a-mvmlpc_apply(s,Q),'fro')<1e-9);
% The radial feature design for a small sample can have no nullspace.
o.rank=2;
tiny=mvmlpc_train({X{1}(1:28,:),X{2}(1:28,:)},Y(1:28,:),Q,V,o);
[z,b]=mvmlpc_sparse_codes(tiny,Y(1:28,:));
assert(isequaln(tiny,z)&&b.before==b.after&&b.newObjective==b.objective);
reject(@()mvmlpc_sparse_codes(mvmlpc_pack(m),Y));
reject(@()mvmlpc_sparse_codes(m,Y(1:end-1,:)));
reject(@()mvmlpc_sparse_codes(m,Y,ones(n,4)));
bad=m;bad.codeMap.W(1)=bad.codeMap.W(1)+.01;
reject(@()mvmlpc_sparse_codes(bad,Y));
bad=m;bad.codeMap.bias(1)=NaN;
reject(@()mvmlpc_sparse_codes(bad,Y));
bad=m;bad.opt.pressCodes=true;
reject(@()mvmlpc_sparse_codes(bad,Y));
% PRESS training offsets influence the sufficient statistics, and are
% absent from the deployed response map. Reject an unrelated shift.
o.rank=[];o.pressCodes=true;
[D,~]=mv_design(X,Y,Q,o);p=mv_train(D,o);
shift=D.warm.pressShift;
[z,b]=mvmlpc_sparse_codes(p,Y,shift);
assert(b.newObjective<=b.objective&&isequal(p.codeMap,z.codeMap));
reject(@()mvmlpc_sparse_codes(p,Y,zeros(size(shift))));
disp('PASS sparse TT codes, matched ridge moments, objective and frozen predictions');
end

function reject(f)
failed=false;
try
    f();
catch e
    failed=strcmp(e.identifier,'MV:sparseCodes');
end
assert(failed);
end
