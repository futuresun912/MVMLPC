function bench_adaptive(file,names,splits)
%BENCH_ADAPTIVE Compare complete V2 and adaptive V3 TT pipelines at 60%.
% One paired fit per split includes view design, optimization, validation
% and packing. Prediction includes transforms, scores and binary decisions.
% Data loading, external image PCA, row selection, options and compilation
% are outside the CPU timers. The two methods can yield different scores.
% Check V3 output against mvmlpc_apply on that same packed V3 model.
if nargin<1,file='adaptive_cpu.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,n_train,n_validation,n_test,fit_first,pair1_first,' ...
    'chain_mex,prox_mex,counts_mex,rbf_mex,v2_gain,v3_gain,v2_bytes,v3_bytes,' ...
    'v2_fit_cpu_s,v3_fit_cpu_s,fit_speedup,v2_predict_cpu_s,v3_predict_cpu_s,' ...
    'predict_speedup,v3_max_score_diff,v3_decision_changes,' ...
    'v2_pair1_s,v3_pair1_s,v2_pair2_s,v3_pair2_s,' ...
    'v2_pair3_s,v3_pair3_s,v2_pair4_s,v3_pair4_s\n']);
kernels={'mv_chain_mex','mlpc_prox_v8_mex','mlpc_counts_v11_mex','mv_rbf_mex'};
native=cellfun(@(x)exist(x,'file')==3,kernels);
tags={'v2','v3'};order=[1 2];
for d=1:numel(names)
    name=names{d};
    for split=splits
        [X,Y,I,J,T]=mv_data(name,split,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        A=ix(I);B=ix(J);Q=ix(T);R=Y(I,:);V=Y(J,:);
        opts={transfer_options(name,split,'TT'),adaptive_options(name,split,'TT')};
        models=cell(1,2);fit=zeros(1,2);
        for j=order
            start=cputime;
            models{j}=mvmlpc_pack(mvmlpc_train(A,R,B,V,opts{j}));
            fit(j)=cputime-start;
        end
        v2=models{1};v3=models{2};
        a=whos('v2');b=whos('v3');
        [expected,labels]=mvmlpc_apply(v3,Q);
        times=zeros(4,2);err=0;changed=0;
        for k=0:4
            % Pair 0 warms both predictors. Reverse each subsequent pair.
            run=order;if mod(k,2)==0,run=fliplr(run);end
            for j=run
                if j==1
                    start=cputime;
                    [s,h]=mvmlpc_apply(v2,Q);
                else
                    start=cputime;
                    [s,h]=mvmlpc_predict_fast(v3,Q);
                end
                elapsed=cputime-start;
                if k>0,times(k,j)=elapsed;end
                if j==2
                    err=max(err,max(abs(expected(:)-s(:))));
                    changed=max(changed,nnz(labels~=h));
                    assert(all(isfinite(s(:))) && err<1e-10 && changed==0);
                end
            end
        end
        pred=median(times,1);
        row=[native,v2.gain,v3.gain,a.bytes,b.bytes,fit,fit(1)/fit(2),...
            pred,pred(1)/pred(2),err,changed,reshape(times',1,[])];
        fprintf(fid,'%s,%d,%d,%d,%d,%s,%s',name,split,numel(I),numel(J),...
            numel(T),tags{order(1)},tags{order(1)});
        fprintf(fid,',%.15g',row);fprintf(fid,'\n');
        fprintf('%s %d, fit %.3fx, prediction %.3fx, max score error %.3g\n',...
            name,split,fit(1)/fit(2),pred(1)/pred(2),err);
        order=fliplr(order);
    end
end
end
