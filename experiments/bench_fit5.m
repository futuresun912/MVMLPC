function bench_fit5(file,names,splits)
%BENCH_FIT5 Compare screened and ordinary V4 TT with the same design.
% Time one shared design, then paired mv_train calls in alternating order.
% Report medians of four pairs on small tasks, one pair on image tasks.
% Validation and predictions check parity outside both timing windows.
if nargin<1,file='fit5.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,pairs,fast_first,chain_mex,prox_mex,design_cpu,fit_cpu,' ...
    'fast_fit_cpu,fit_ratio,including_design_ratio,trials,screened,' ...
    'max_objective_diff,max_score_diff,decision_changes,gain\n']);
order=[1 2];native=[exist('mv_chain_mex','file')==3 exist('mlpc_prox_v8_mex','file')==3];
for d=1:numel(names)
    name=names{d};
    for k=splits
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        o=response_options(name,k,'TT');A=ix(I);B=ix(J);U=ix(T);
        clear X ix
        t=cputime;
        [D,Q]=mv_design(A,Y(I,:),B,o);
        design=cputime-t;
        clear A B
        pairs=4;if strcmp(o.mode,'image'),pairs=1;end
        times=zeros(pairs,2);
        for rep=1:pairs
            run=order;if mod(rep,2)==0,run=fliplr(run);end
            for j=run
                o.fastFit=(j==2);
                t=cputime;
                [m{j},h{j}]=mv_train(D,o); %#ok<AGROW>
                times(rep,j)=cputime-t;
            end
            assert(isequal(h{1}.steps,h{2}.steps)&&isequal(h{1}.trials,h{2}.trials));
            assert(isequal(h{1}.objective,h{2}.objective)&&isequal(m{1}.F,m{2}.F));
        end
        for j=1:2
            [G,L]=mv_scores(m{j},Q);
            z=mv_validate(m{j},D.Y,Y(J,:),G,L);
            [s{j},p{j}]=mvmlpc_predict_fast(z,U); %#ok<AGROW>
        end
        delta=max(abs(s{1}(:)-s{2}(:)));flips=nnz(p{1}~=p{2});
        assert(delta<1e-10&&flips==0);
        fit=median(times,1);total=design+fit;
        row=[k pairs order(1)==2 native design fit fit(1)/fit(2) total(1)/total(2) ...
            sum(h{1}.trials(:)) h{2}.screened max(abs(h{1}.objective-h{2}.objective)) ...
            delta flips z.gain];
        fprintf(fid,'%s',name);fprintf(fid,',%.17g',row);fprintf(fid,'\n');
        fprintf('%s %d, screened %d of %d trials, training %.3fx with design %.3fx\n',...
            name,k,h{2}.screened,sum(h{1}.trials(:)),fit(1)/fit(2),total(1)/total(2));
        clear D Q U m h z s p
        order=fliplr(order);
    end
end
end
