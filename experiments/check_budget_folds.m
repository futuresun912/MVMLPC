function check_budget_folds(file,names)
%CHECK_BUDGET_FOLDS New rotations for calibration, ablation and sparsity.
% On each rotation every row is tested once and used for calibration once.
if nargin<1,file='budget_folds.csv';end
if nargin<2,names={'emotions','plant','scene'};end
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,seed,fold,format,n_train,n_validation,n_test,gain,parameters,' ...
    'nnz,sparse_nnz,objective,sparse_objective,drift,flips']);
arms={'v5','v6','v7','off'};
for i=1:4
    for q={'acc','auc','macro_f1','micro_f1'}
        fprintf(fid,',%s_%s',arms{i},q{1});
    end
end
fprintf(fid,'\n');
for j=1:numel(names)
    name=names{j};assert(ismember(name,{'emotions','plant','scene'}));
    [X,Y]=mv_data(name,1,true);n=size(Y,1);
    ix=@(id)cellfun(@(x)x(id,:),X,'UniformOutput',false);
    for seed=912501:912502
        rng(seed,'twister');
        fold=mat2cell(randperm(n)',diff(round(n*(0:5)/5)),1);
        for k=1:5
            id=mod(k-1+(0:4),5)+1;
            T=fold{id(1)};J=fold{id(2)};I=vertcat(fold{id(3:5)});
            assert(isequal(sort([I;J;T]),(1:n)'));
            o=budget_options(name,k);V=Y(J,:);
            [D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
            U=mv_transform(ix(T),D.maps);
            for fmt={'TT','TR','CP'}
                o.format=fmt{1};
                [m,h]=mv_train(D,o);
                [g,l]=mv_scores(m,Q);
                fitted=cell(1,4);
                for a=1:4
                    z=m;z.opt.stableCut=a>=3;z.opt.labelShrink=a==2;
                    fitted{a}=mv_validate(z,D.Y,V,g,l*(a~=4));
                end
                z=fitted{3};
                assert(z.gain==fitted{1}.gain && z.gain==fitted{2}.gain && fitted{4}.gain==0);
                [b,r]=mvmlpc_sparse_codes(z,D.Y,D.warm.pressShift);
                assert(r.newObjective<=r.objective && b.nonzeros<=z.nonzeros);
                assert(abs(h.objective(end)-r.objective)<1e-9*max(1,r.objective));
                assert(isequal(any(b.F{end},2),any(z.F{end},2)));
                [G,L]=mv_scores(m,U);[gs,ls]=mv_scores(b,U);
                s=G+z.gain*L;t=gs+b.gain*ls;
                drift=max(abs(s(:)-t(:)));
                flips=nnz(mlpc_decide(s,z.rule)~=mlpc_decide(t,b.rule));
                assert(drift==0 && flips==0);
                fprintf(fid,'%s,%d,%d,%s',name,seed,k,o.format);
                fprintf(fid,',%.17g',[numel(I),numel(J),numel(T),z.gain,z.parameters, ...
                    z.nonzeros,b.nonzeros,r.objective,r.newObjective,drift,flips]);
                for a=1:4
                    t=G+fitted{a}.gain*L;
                    v=mlpc_metrics(Y(T,:),t,mlpc_decide(t,fitted{a}.rule));
                    fprintf(fid,',%.17g',[v.acc,v.auc,v.macro,v.micro]);
                end
                fprintf(fid,'\n');
            end
            fprintf('PASS %s %d fold %d\n',name,seed,k);
        end
    end
end
end
