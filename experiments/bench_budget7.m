function bench_budget7(file,names,splits)
%BENCH_BUDGET7 Compare TT training on the same raw views, 60/20/20.
% Alternate order across partitions. Hold the inference engine fixed.
% Disk access, image PCA, test scoring and equivalence checks are untimed.
if nargin<1,file='budget_cpu.csv';end
tasks={'emotions','plant','scene','pascal07','mirflickr'};
if nargin<2||isempty(names),names=tasks;end
if nargin<3,splits=1:5;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,arm,first,cpu_s,design_s,solver_s,validation_s,freeze_s,' ...
    'bytes,landmarks,rank,initial,final,gain,score_diff,flips,acc,auc,macro_f1,micro_f1\n']);
for d=1:numel(names)
    name=names{d};id=find(strcmp(tasks,name));assert(isscalar(id));
    for k=splits
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        A=ix(I);B=ix(J);Q=ix(T);R=Y(I,:);V=Y(J,:);clear X ix
        opts={shrink_options(name,k),budget_options(name,k,'TT',true)};
        arms={'v6','compact'};order=[1 2];
        if mod(id+k,2),order=[2 1];end
        for i=order
            o=opts{i};
            t=cputime;
            [D,Z]=mv_design(A,R,B,o);
            u=cputime;
            [m,h]=mv_train(D,o);
            w=cputime;
            [G,L]=mv_scores(m,Z);
            [m,h.validation]=mv_validate(m,R,V,G,L);
            x=cputime;
            p=mvmlpc_compile(mvmlpc_pack(m),true);
            y=cputime;
            elapsed(i)=y-t; %#ok<AGROW>
            info=whos('p');landmarks=sum(cellfun(@(b)size(b.landmarks,1),D.maps));
            [a,b]=mvmlpc_infer(p,Q);
            [s,z]=mvmlpc_apply(m,Q);
            err=max(abs(a(:)-s(:)));flips=nnz(b~=z);
            assert(err<1e-9 && flips==0 && all(diff(h.objective)<=1e-8));
            v=mlpc_metrics(Y(T,:),a,b);
            fprintf(fid,'%s,%d,%s,%d',name,k,arms{i},i==order(1));
            fprintf(fid,',%.17g',[y-t u-t w-u x-w y-x info.bytes landmarks ...
                size(D.warm.U,2) h.objective(1) h.objective(end) m.gain ...
                err flips v.acc v.auc v.macro v.micro]);fprintf(fid,'\n');
            clear m p D Z
        end
        fprintf('PASS %s %d V6 %.3f compact %.3f ratio %.3f\n',name,k,elapsed,elapsed(1)/elapsed(2));
        clear A B Q
    end
end
end
