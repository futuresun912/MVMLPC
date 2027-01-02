function test_response()
%TEST_RESPONSE Check feature construction and the paired transfer contract.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(41,'twister');
X={randn(88,9),randn(88,13)};Y=double(rand(88,6)>.65);
take=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
I=1:52;J=53:71;T=72:88;
o=mv_options(struct('adaptive',true,'gains',[0 16],'transfer','ridge',...
    'responseCodes',true,'maxIter',2,'tailCoverage',.5));
for k=[6 3]
    o.rank=k;
    [D,Q]=mv_design(take(I),Y(I,:),take(J),o);
    C=cellfun(@(v,w)v*w,D.X,D.warm.W,'UniformOutput',false);
    latent=C{1}+C{2};
    latent=latent-mean(latent,1);
    latent=latent/sqrt(mean(sum(latent.^2,2)));
    A=[D.X{1}(:,1:end-1),D.X{2}(:,1:end-1)];
    [features,map]=mv_response_features(A,D.warm,true);
    if k==6
        exact=[latent abs(latent) latent.^2];
    else
        [~,ids]=sort(sum(latent.^2,2));
        anchors=latent(ids,:);
        assert(norm(anchors-map.anchors,'fro')<1e-10);
        exact=zeros(numel(I));
        for c=1:numel(I)
            exact(:,c)=exp(-4*sum((latent-anchors(c,:)).^2,2));
        end
    end
    assert(max(abs(features(:)-exact(:)))<1e-10);
    for fmt={'TT','TR','CP'}
        o.format=fmt{1};z=o;z.responseCodes=false;
        m=mv_train(D,o);r=mv_train(D,z);
        assert(isequal(m.F,r.F)&&isequal(m.maps,r.maps));
        C=mv_code_fit({[exact ones(numel(I),1)]},m.F{end}(1:end-1,:),o.codeRidge);
        assert(norm(mv_codes(m,D.X)-(exact*C.W+C.bias),'fro')<1e-8);
        [g,l]=mv_scores(m,Q);
        a=mv_validate(m,D.Y,Y(J,:),g,l);
        b=mv_validate(m,D.Y,1-Y(J,:),g,l);
        assert(isequal(a.codeMap,b.codeMap)&&isequal(a.F,b.F));
        [s,h]=mvmlpc_apply(a,take(T));
        p=mvmlpc_compile(mvmlpc_pack(a));
        [v,f]=mvmlpc_infer(p,take(T));
        assert(norm(s-v,'fro')<1e-10&&isequal(h,f));
        t=mvmlpc_infer(p,take(T(1)));
        assert(norm(t-v(1,:))<1e-10);
    end
    b=mvmlpc_refit(take(I),Y(I,:),take(J),Y(J,:),o);
    assert(isequal(a.rule,b.rule)&&a.gain==b.gain);
    assert(size(b.F{end},1)==numel(I)+numel(J)+1);
end
% Degenerate inputs never introduce nonfinite features.
Z=mv_response_features(ones(size(A)),D.warm,true);
assert(all(isfinite(Z(:))));
rejected=false;
try
    mv_options(struct('responseCodes',true));
catch err
    rejected=strcmp(err.identifier,'MV:response');
end
assert(rejected);
disp('PASS response coordinates, matched cores, frozen inference and refitting');
end
