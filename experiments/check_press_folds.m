function check_press_folds(file,shrink)
%CHECK_PRESS_FOLDS Two five-fold rotations separate from the main splits.
% Within each rotation all rows are tested once and used for calibration
% once. Test labels are used only after all decision rules are fixed.
% Set shrink=true for the V6 study, with two new seeds and a V5 control.
if nargin<1,file='press_folds.csv';end
if nargin<2,shrink=false;end
validateattributes(shrink,{'logical'},{'scalar'});
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,repeat,seed,fold,n_train,n_validation,n_test,format,model,' ...
    'gain,acc,auc,macro_f1,micro_f1\n']);
names={'emotions','plant','scene'};
arms={'press','uncorrected','response','off'};
if shrink,arms{end+1}='previous';end
count=0;
for j=1:numel(names)
    name=names{j};
    [X,Y]=mv_data(name,1,true);n=size(Y,1);
    ix=@(id)cellfun(@(x)x(id,:),X,'UniformOutput',false);
    for rep=1:2
        seed=912300+100*shrink+rep;rng(seed,'twister');
        fold=mat2cell(randperm(n)',diff(round(n*(0:5)/5)),1);
        seen=zeros(n,3);
        for k=1:5
            id=mod(k-1+(0:4),5)+1;
            T=fold{id(1)};J=fold{id(2)};I=vertcat(fold{id(3:5)});
            assert(isequal(sort([I;J;T]),(1:n)'));
            seen(I,1)=seen(I,1)+1;seen(J,2)=seen(J,2)+1;seen(T,3)=seen(T,3)+1;
            if shrink,o=shrink_options(name,k);else,o=press_options(name,k);end
            [D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
            V=Y(J,:);U=mv_transform(ix(T),D.maps);
            A=cellfun(@(x)x(:,1:end-1),D.X,'UniformOutput',false);
            A=horzcat(A{:});
            [R,remap]=mv_response_features(A,D.warm,true,zeros(size(D.warm.pressShift)));
            [F,oldmap]=mv_response_features(A,D.warm,true);
            for fmt={'TT','TR','CP'}
                o.format=fmt{1};
                m=mv_train(D,o);
                B=m.F{end}(1:end-1,:);
                ctrl=m;ctrl.codeMap=mv_code_fit({[R ones(numel(I),1)]},B,o.codeRidge);
                ctrl.codeMap.response=remap;
                old=m;old.codeMap=mv_code_fit({[F ones(numel(I),1)]},B,o.codeRidge);
                old.codeMap.response=oldmap;
                models={m,ctrl,old,m};
                if shrink
                    previous=m;previous.opt.labelShrink=false;
                    models{end+1}=previous;
                end
                for h=1:numel(models)
                    [g,l]=mv_scores(models{h},Q);
                    if h==4,l(:)=0;end
                    models{h}=mv_validate(models{h},D.Y,V,g,l);
                end
                for h=1:numel(models)
                    z=models{h};[g,l]=mv_scores(z,U);
                    s=g+z.gain*l;
                    v=mlpc_metrics(Y(T,:),s,mlpc_decide(s,z.rule));
                    fprintf(fid,'%s,%d,%d,%d,%d,%d,%d,%s,%s',name,rep,seed,k,...
                        numel(I),numel(J),numel(T),o.format,arms{h});
                    fprintf(fid,',%.17g',[z.gain v.acc v.auc v.macro v.micro]);
                    fprintf(fid,'\n');count=count+1;
                end
            end
        end
        assert(isequal(seen,repmat([3 1 1],n,1)));
        fprintf('PASS %s seed %d\n',name,seed);
    end
end
assert(count==90*numel(arms));
end
