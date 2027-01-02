function run_shrink(file,names,splits)
%RUN_SHRINK Train V6 on both budgets and all formats without cached scores.
% Run from the repository root. Each fit sees only development labels.
% The 80% refit retains the gains and thresholds fitted during phase one.
if nargin<1,file='shrink_direct.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['protocol,dataset,split,format,gain,initial,final,acc,auc,macro_f1,micro_f1,'...
    'max_score_diff,decision_changes,design_cpu_s,fit_cpu_s\n']);
for j=1:numel(names)
    name=names{j};
    for k=splits
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        o=shrink_options(name,k);
        test=ix(T);fixed=struct();
        for phase=1:2
            start=cputime;
            if phase==1
                protocol='press';[D,Z]=mv_design(ix(I),Y(I,:),ix(J),o);
            else
                protocol='refit_press';
                [D,~]=mv_design(ix([I;J]),Y([I;J],:),ix(I(1)),o);
            end
            design=cputime-start;
            for tag={'TT','TR','CP'}
                key=tag{1};o.format=key;
                start=cputime;
                [m,h]=mv_train(D,o);
                if phase==1
                    [G,L]=mv_scores(m,Z);
                    m=mv_validate(m,D.Y,Y(J,:),G,L);
                    fixed.(key)=struct('gain',m.gain,'rule',m.rule);
                else
                    m.gain=fixed.(key).gain;m.rule=fixed.(key).rule;
                end
                p=mvmlpc_compile(m,true);fit=cputime-start;
                [S,H]=mvmlpc_infer(p,test);
                [a,b]=mvmlpc_apply(m,test);
                err=max(abs(S(:)-a(:)));changes=nnz(b~=H);
                assert(err<1e-9 && changes==0 && all(diff(h.objective)<=1e-8));
                v=mlpc_metrics(Y(T,:),S,H);
                fprintf(fid,'%s,%s,%d,%s',protocol,name,k,key);
                fprintf(fid,',%.17g',[m.gain h.objective(1) h.objective(end) v.acc v.auc ...
                    v.macro v.micro err changes design fit]);fprintf(fid,'\n');
                clear m p
            end
            fprintf('PASS %s %d %s all formats\n',name,k,protocol);
            clear D Z
        end
        clear X ix
    end
end
end
