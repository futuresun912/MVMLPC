function check_response_folds(file)
%CHECK_RESPONSE_FOLDS Two new paired, five-fold rotations on each small task.
% setup_mvmlpc; check_response_folds('response_folds.csv')
% Reproduce the saved row orders with GNU Octave 9.4 randperm. Each repeat
% tests every row once. The two repeats use the same underlying observations.
if nargin<1,file='response_folds.csv';end
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
fid=fopen(file,'w');assert(fid>0);closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,repeat,seed,fold,n_train,n_validation,n_test,format,model,' ...
    'gain,acc,auc,macro_f1,micro_f1,auc_label,auc_valid,score_mse\n']);
tasks={'emotions','plant','scene'};sizes=[593 978 2407];
seeds=[912201 912202];formats={'TT','TR','CP'};
models={'response','linear','noLocal'};
rows=0;
for d=1:numel(tasks)
    name=tasks{d};
    [X,Y]=mv_data(name,1,true); % All original rows, ignore benchmark splits.
    n=size(Y,1);assert(n==sizes(d));
    ix=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
    for rep=1:numel(seeds)
        rng(seeds(rep),'twister');
        folds=mat2cell(randperm(n)',diff(round(n*(0:5)/5)),1);
        uses=zeros(n,3);
        for k=1:5
            turn=mod(k-1+(0:4),5)+1;
            T=folds{turn(1)};J=folds{turn(2)};I=vertcat(folds{turn(3:5)});
            % A permutation of all row IDs proves disjointness and coverage.
            assert(isequal(sort([I;J;T]),(1:n)'));
            uses(I,1)=uses(I,1)+1;uses(J,2)=uses(J,2)+1;uses(T,3)=uses(T,3)+1;
            o=response_options(name,k);
            [D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
            V=Y(J,:);U=mv_transform(ix(T),D.maps);
            for j=1:numel(formats)
                o.format=formats{j};
                m=mv_train(D,o);
                assert(isfield(m.codeMap,'response'));
                % Keep the objective, cores and training codes identical.
                linear=m;linear.opt.responseCodes=false;
                linear.codeMap=mv_code_fit(D.X,m.F{end}(1:end-1,:),o.codeRidge);
                disabled=m;disabled.opt.gains=0;
                [G,L]=mv_scores(m,Q);
                [~,linearL]=mv_scores(linear,Q);
                fitted={mv_validate(m,D.Y,V,G,L), ...
                        mv_validate(linear,D.Y,V,G,linearL), ...
                        mv_validate(disabled,D.Y,V,G,L)};
                assert(fitted{3}.gain==0);
                [G,L]=mv_scores(m,U);
                [~,linearL]=mv_scores(linear,U);
                parts={L,linearL,zeros(size(G))};
                W=Y(T,:);
                for b=1:numel(models)
                    z=fitted{b};
                    S=G+z.gain*parts{b};
                    v=mlpc_metrics(W,S,mlpc_decide(S,z.rule));
                    fprintf(fid,'%s,%d,%d,%d,%d,%d,%d,%s,%s', ...
                        name,rep,seeds(rep),k,numel(I),numel(J),numel(T), ...
                        o.format,models{b});
                    fprintf(fid,',%.17g',[z.gain v.acc v.auc v.macro v.micro ...
                        v.auc_label v.auc_example_valid mean((S(:)-W(:)).^2)]);
                    fprintf(fid,'\n');rows=rows+1;
                end
            end
        end
        assert(isequal(uses,repmat([3 1 1],n,1)));
        fprintf('PASS %s seed %d, all %d samples trained/validated/tested 3/1/1 times.\n', ...
            name,seeds(rep),n);
    end
end
assert(rows==270);
fprintf('PASS %d paired experiment rows.\n',rows);
end
