function test_path()
%TEST_PATH Pairwise contraction, independent map fits and frozen calibration.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(841,'twister');
X={randn(184,5),randn(184,4),randn(184,3)};
Y=double(X{1}(:,1:3)+X{2}(:,1:3)+.5*X{3}>.7);
Y(:,4)=0;
a=1:129;b=130:162;c=163:184;
ix=@(i)cellfun(@(z)z(i,:),X,'UniformOutput',false);
R=Y(a,:);V=Y(b,:);Q=ix(b);U=ix(c);
o=mv_options(struct('mode','linear','adaptive',true,'transfer','ridge',...
    'responseCodes',true,'pressCodes',true,'maxIter',2,'stableCut',true,...
    'gains',[0 128],'rank',3,'fastSweep',true));
[D,Z]=mv_design(ix(a),R,Q,o);T=mv_transform(U,D.maps);
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    before=rng;
    [p,h]=mvmlpc_train_path(ix(a),R,Q,V,o);
    assert(isequal(before,rng));
    [m,base]=mv_train(D,o);
    assert(isequal(h.objective,base.objective));
    z=h.selection;
    [B,H]=mv_path_targets(m);
    assert(isequal(sign(B),sign(H)) && abs(norm(B,'fro')-norm(H,'fro'))<1e-10);
    % Independently solve each scalar ridge problem, without the path.
    w=cellfun(@(x)x(:,1:end-1),D.X,'UniformOutput',false);
    t=m.codeMap.response;
    K=mv_response_features(horzcat(w{:}),t,false,D.warm.pressShift);
    for j=1:numel(z.grid)
        for k=1:numel(z.mixes)
            x=z.mixes(k);
            m.codeMap=mv_code_fit({[K ones(numel(a),1)]},(1-x)*B+x*H,z.grid(j));
            m.codeMap.response=t;
            [G,L]=mv_scores(m,Z);
            gain=max(0,min(128,sum(sum((V-G).*L))/max(realmin,sum(L(:).^2))));
            e=V-G-gain*L;
            assert(abs(mean(e(:).^2)-z.mse(j,k))<1e-11);
            if z.codeRidge==z.grid(j) && z.mix==x,selected=m;end
        end
    end
    % Only the chosen map and the shared row survive compilation.
    assert(size(p.F{end},1)==1 && ~isfield(p,'X'));
    assert(abs(min(z.mse(:))-z.mse(z.grid==z.codeRidge,z.mixes==z.mix))<1e-13);
    [G,L]=mv_scores(selected,T);
    C=direct(m,D,T);basis=mv_pair_basis(m,D);
    assert(norm(C-mv_pair_scores(T,basis),'fro')<1e-10);
    expected=G+z.gain*L+z.pairWeight*(C-mean(direct(m,D,Z),1));
    [S,J]=mvmlpc_infer(p,U);
    assert(norm(expected-S,'fro')<1e-9 && isequal(J,mlpc_decide(expected,p.rule)));
    assert(norm(S(1,:)-mvmlpc_infer(p,ix(c(1))),'fro')<1e-10);
    [plain,selection]=mvmlpc_train_path(ix(a),R,Q,V,o,false,false);
    assert(~isfield(plain,'pairTerm') && selection.selection.pairWeight==0);
    selected=mv_adaptive(selected,R,V,mv_forward(Z,m.F,m.shape,...
        repmat(m.F{end}(end,:),numel(b),1)),mv_forward(Z,m.F,m.shape,mv_codes(selected,Z)));
    [raw,pred]=mvmlpc_infer(plain,U);
    assert(norm(raw-G-selected.gain*L,'fro')<1e-9);
    assert(isequal(pred,mlpc_decide(G+selected.gain*L,selected.rule)));
    [ref,hh]=mvmlpc_train_path(ix(a),R,Q,V,o,true);
    assert(isequal(z,hh.selection) && isequal(ref.rule,p.rule) && ref.gain==p.gain);
    assert(all(isfinite(reshape(mvmlpc_infer(ref,U),[],1))));
end
% A one-view design has exactly zero cross products. Degenerate labels
% and features must still admit a finite, query-independent fallback.
[one,d]=mvmlpc_train_path({zeros(18,2)},zeros(18,2),{zeros(6,2)},zeros(6,2),...
    struct('mode','linear','maxIter',1));
assert(~isfield(one,'pairTerm') && d.selection.pairWeight==0);
assert(all(isfinite(reshape(mvmlpc_infer(one,{zeros(2,2)}),[],1))));
o.penalty='ridge';
[~,u]=mvmlpc_train_path(ix(a),R,Q,V,o);
assert(u.selection.mix==0);
o.penalty='exclusive';o.sparseCodes=true;
[thin,hh]=mvmlpc_train_path(ix(a),R,Q,V,o);
assert(isfield(hh,'sparsification') && isequal(mvmlpc_infer(thin,U),S));
invalid(@()mvmlpc_train_path(ix(a),R,Q,V(2:end,:),o),'MV:pathValidation');
o.sparseCodes=false;o.part='global';
invalid(@()mvmlpc_train_path(ix(a),R,Q,V,o),'MV:path');
fprintf('PASS path selection, fixed supports, pair responses, compiled inference and refit.\n');
end

function C=direct(m,D,Z)
% Explicitly evaluate one view at a time, then enumerate distinct pairs.
n=size(Z{1},1);A=cellfun(@(x)repmat(mean(x,1),n,1),D.X,'UniformOutput',false);
b=repmat(m.F{end}(end,:),n,1);base=mv_forward(A,m.F,m.shape,b);
v=cell(size(A));C=zeros(size(base));
for j=1:numel(A)
    a=A;a{j}=Z{j};
    v{j}=mv_forward(a,m.F,m.shape,b)-base;
    for k=1:j-1,C=C+v{j}.*v{k};end
end
mu=mean(D.Y,1);C=C./sqrt(.01+mu.*(1-mu));
end

function invalid(f,id)
try
    f();
catch e
    assert(strcmp(e.identifier,id));return
end
error('Expected an error.');
end
