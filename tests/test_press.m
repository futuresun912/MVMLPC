function test_press()
%TEST_PRESS Compare the deleted ridge response with explicit refits at
% fixed features, regularization and output coordinates in both systems.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(57,'twister');
for width=[4 32]
    n=18;
    X={randn(n,width),randn(n,2)};Y=double(rand(n,5)>.55);
    for rank=[3 5]
        for standard=[false true]
            o=mv_options(struct('transfer','ridge','responseCodes',true,...
                'pressCodes',true,'ridge',.21,'rank',rank,'mode','linear',...
                'standardizeRank',standard,'compact',false,'maxIter',2));
            D=mv_design(X,Y,X,o);
            a=[D.X{1}(:,1:end-1),D.X{2}(:,1:end-1)];
            w=D.warm;target=Y;
            if rank<5
                if standard
                    scale=sqrt(.01+w.mu.*(1-w.mu));
                    target=(Y./(scale.^2))*w.U;
                else
                    target=Y*w.U;
                end
            end
            full=D.X{1}*w.W{1}+D.X{2}*w.W{2}+mean(target,1);
            leave=full+w.pressShift;
            for i=1:n
                k=setdiff(1:n,i);
                mu=mean(a(k,:),1);b=mean(target(k,:),1);
                z=a(k,:)-mu;
                pred=b+(a(i,:)-mu)*((z'*z+w.ridge*eye(size(a,2)))\(z'*(target(k,:)-b)));
                assert(norm(pred-leave(i,:))<2e-10);
            end
            assert(all(w.leverage>=1/n & w.leverage<1));
        end
    end
end
% A nearly interpolating design must stay finite.
[shift,h]=mv_press_shift(eye(8),eye(8),ones(8,1),eps,true,ones(8,2));
assert(all(h==1)&&all(isfinite(shift(:)))&&max(abs(shift(:)))<=99.0001);
rng(644,'twister');X={randn(262,8),randn(262,11)};Y=double(rand(262,5)>.7);
Q={randn(27,8),randn(27,11)};V=double(rand(27,5)>.7);
o=mv_options(struct('adaptive',true,'transfer','ridge','gains',[0 16],...
    'responseCodes',true,'pressCodes',true,'maxIter',2,'rank',3));
for fmt={'TT','TR','CP'}
    o.format=fmt{1};
    m=mvmlpc_train(X,Y,Q,V,o);
    ctrl=o;ctrl.pressCodes=false;oldModel=mvmlpc_train(X,Y,Q,V,ctrl);
    assert(isequal(m.F,oldModel.F)&&isequal(m.maps,oldModel.maps));
    assert(~isfield(m.codeMap.response,'pressShift'));
    z=mvmlpc_train(X,Y,Q,1-V,o);
    assert(isequal(z.codeMap,m.codeMap)&&isequal(z.F,m.F));
    [s,u]=mvmlpc_apply(m,Q);
    fast=o;fast.fastFit=true;fast.sparseCodes=strcmp(o.format,'TT');
    [z,h]=mvmlpc_train(X,Y,Q,V,fast);
    if fast.sparseCodes
        b=h.sparsification;
        assert(b.after<=b.before&&b.newObjective<=b.objective&&z.nonzeros<=m.nonzeros);
    end
    p=mvmlpc_compile(mvmlpc_pack(z),true);
    [t,v]=mvmlpc_infer(p,Q);
    assert(max(abs(s(:)-t(:)))<1e-10&&isequal(u,v));
    one=mvmlpc_infer(p,{Q{1}(1,:),Q{2}(1,:)});
    assert(norm(one-t(1,:))<1e-10);
    refit=mvmlpc_refit(X,Y,Q,V,fast);
    assert(isequal(m.rule,refit.rule)&&m.gain==refit.gain);
end
reject(@()mv_options(struct('pressCodes',true)),'MV:pressCodes');
reject(@()mv_options(struct('sparseCodes',true)),'MV:sparseCodes');
reject(@()mv_train(mv_design(X,Y,Q,ctrl),o),'MV:pressDesign');
disp('PASS PRESS direct refits, isolation, compact inference and optional sparsification');
end

function reject(f,id)
caught=false;
try
    f();
catch err
    caught=strcmp(err.identifier,id);
end
assert(caught);
end
