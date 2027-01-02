function check_rare(file)
%CHECK_RARE Paired Plant sensitivity study on two new five-fold rotations.
% setup_mvmlpc; check_rare('rare_holdouts.csv')
% The published CSV uses Octave 9.4 randperm. Within each repeat every
% row is tested once, validated once and trained on three times. The two
% repeats reuse the same data and are not independent population samples.
if nargin<1,file='rare_holdouts.csv';end
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
[X,Y]=mv_data('plant',1,true); % All original rows, ignore benchmark splits.
n=size(Y,1);assert(isequal(size(Y),[978 12]));
ix=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
seeds=[912101 912102];formats={'TT','TR','CP'};
models={'v2','v3','v3_no_tail'};
fid=fopen(file,'w');assert(fid>0);closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,repeat,seed,fold,n_train,n_validation,n_test,format,model,' ...
    'gain,acc,auc,macro_f1,micro_f1\n']);
rows=0;
for rep=1:2
    rng(seeds(rep),'twister');
    folds=mat2cell(randperm(n)',diff(round(n*(0:5)/5)),1);
    uses=zeros(n,3);
    for k=1:5
        % Test on k, validate on the next fold and train on the other three.
        turn=mod(k-1+(0:4),5)+1;
        T=folds{turn(1)};J=folds{turn(2)};I=vertcat(folds{turn(3:5)});
        assert(isequal(sort([I;J;T]),(1:n)'));
        uses(I,1)=uses(I,1)+1;uses(J,2)=uses(J,2)+1;uses(T,3)=uses(T,3)+1;
        opts={transfer_options('plant',k),adaptive_options('plant',k)};
        for version=1:2
            o=opts{version};
            [D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
            U=mv_transform(ix(T),D.maps);
            for j=1:3
                o.format=formats{j};
                m=mv_train(D,o);
                [G,L]=mv_scores(m,Q);
                m=mv_validate(m,D.Y,Y(J,:),G,L);
                [G,L]=mv_scores(m,U);
                S=G+m.gain*L;
                rules={m.rule};
                if version==2
                    % Setting tailCoverage=0 only removes this extra decision.
                    % Keep exactly the same score matrix, gain and pooled rule.
                    rules{2}=m.rule;
                    if isfield(m.rule,'tail'),rules{2}=rmfield(m.rule,'tail');end
                end
                for b=1:numel(rules)
                    H=mlpc_decide(S,rules{b});
                    v=mlpc_metrics(Y(T,:),S,H);
                    fprintf(fid,'plant,%d,%d,%d,%d,%d,%d,%s,%s', ...
                        rep,seeds(rep),k,numel(I),numel(J),numel(T), ...
                        o.format,models{version+b-1});
                    fprintf(fid,',%.17g',[m.gain v.acc v.auc v.macro v.micro]);
                    fprintf(fid,'\n');rows=rows+1;
                end
            end
        end
    end
    assert(isequal(uses,repmat([3 1 1],n,1)));
end
assert(rows==90);
fprintf('PASS Plant, %d rows, all %d samples tested once per repeat.\n',rows,n);
end
