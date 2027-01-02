function bench_formats6(file,names)
%BENCH_FORMATS6 Compare one joint V6 training call with separate V6 fits.
% First 60/20/20 split per dataset. Alternate order by dataset, one pair
% each. CPU time includes all feature construction and validation, and
% excludes loading, split extraction, predictions and parity checks.
if nargin<1,file='formats6.csv';end
tasks={'emotions','plant','scene','pascal07','mirflickr'};
if nargin<2,names=tasks;end
tags={'TT','TR','CP'};
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,joint_first,n_train,n_validation,n_test,separate_cpu_s,'...
    'joint_cpu_s,speedup,format,gain,objective,history_equal,rule_equal,'...
    'factors_equal,max_score_diff,decision_changes\n']);
for d=1:numel(names)
    name=names{d};index=find(strcmp(tasks,name));assert(isscalar(index));
    [X,Y,I,J,T]=mv_data(name,1,true);
    ix=@(id)cellfun(@(x)x(id,:),X,'UniformOutput',false);
    A=ix(I);B=ix(J);U=ix(T);R=Y(I,:);V=Y(J,:);clear X ix Y
    o=shrink_options(name,1);
    order=[1 2];if mod(index,2)==0,order=[2 1];end
    elapsed=zeros(1,2);m=struct();h=struct();
    for arm=order
        if arm==1
            a=o;
            start=cputime;
            for k=1:3
                key=tags{k};a.format=key;
                [m.(key),h.(key)]=mvmlpc_train(A,R,B,V,a);
            end
        else
            start=cputime;
            [z,r]=mvmlpc_train_formats(A,R,B,V,o);
        end
        elapsed(arm)=cputime-start;
    end
    ratio=elapsed(1)/elapsed(2);
    for k=1:3
        key=tags{k};p=m.(key);q=z.(key);
        history=isequaln(h.(key),r.(key));
        rule=isequaln(p.rule,q.rule)&&isequal(p.gain,q.gain);
        factors=isequal(p.F,q.F);
        [s,y]=mvmlpc_predict_fast(p,U);
        [u,t]=mvmlpc_predict_fast(q,U);
        delta=max(abs(s(:)-u(:)));flips=nnz(y~=t);
        assert(history&&rule&&factors&&delta==0&&flips==0);
        fprintf(fid,'%s,1,%d,%d,%d,%d,%.17g,%.17g,%.17g,%s',name,...
            order(1)==2,numel(I),numel(J),numel(T),elapsed,ratio,key);
        fprintf(fid,',%.17g',[q.gain r.(key).objective(end) history rule factors delta flips]);
        fprintf(fid,'\n');
        clear p q
    end
    fprintf('%s, separate %.3f joint %.3f CPU seconds, %.3fx\n',name,elapsed,ratio);
    clear m h z r A B U
end
end
