function bench_response(file,names,splits)
%BENCH_RESPONSE Compare V3 and V4 end to end for 60% TT training.
% Fit includes training, validation, packing and V4 model compilation.
% Batch prediction includes view preparation, transfer and label decisions.
% Disk access, external image PCA and building native kernels are excluded.
% V3 and V4 are different estimators. Check V4 against itself before freezing.
if nargin<1,file='response_cpu.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,n_train,n_validation,n_test,fit_first,pair1_first,' ...
    'chain_mex,prox_mex,counts_mex,rbf_mex,sym_mex,lift_mex,' ...
    'v3_gain,v4_gain,v3_bytes,v4_bytes,v3_fit_cpu_s,v4_fit_cpu_s,fit_speedup,' ...
    'v3_predict_cpu_s,v4_predict_cpu_s,predict_speedup,v4_max_score_diff,v4_decision_changes,' ...
    'v3_pair1_s,v4_pair1_s,v3_pair2_s,v4_pair2_s,' ...
    'v3_pair3_s,v4_pair3_s,v3_pair4_s,v4_pair4_s\n']);
kernels={'mv_chain_mex','mlpc_prox_v8_mex','mlpc_counts_v11_mex',...
    'mv_rbf_mex','mv_sym_mex','mv_lift_mex'};
native=cellfun(@(x)exist(x,'file')==3,kernels);
tags={'v3','v4'};order=[1 2];
for d=1:numel(names)
    name=names{d};
    for split=splits
        [X,Y,I,J,T]=mv_data(name,split,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        A=ix(I);B=ix(J);Q=ix(T);R=Y(I,:);V=Y(J,:);
        clear ix X Y
        opts={adaptive_options(name,split,'TT'),response_options(name,split,'TT')};
        fit=zeros(1,2);
        for j=order
            start=cputime;
            m=mvmlpc_pack(mvmlpc_train(A,R,B,V,opts{j}));
            if j==1
                v3=m;
            else
                ref=m;v4=mvmlpc_compile(ref);
            end
            fit(j)=cputime-start;
        end
        clear A B R V m
        a=whos('v3');b=whos('v4');
        [expected,labels]=mvmlpc_predict_fast(ref,Q);
        times=zeros(4,2);err=0;changed=0;
        for k=0:4
            % Warm both paths once and alternate the order for paired calls.
            run=order;if mod(k,2)==0,run=fliplr(run);end
            for j=run
                if j==1
                    start=cputime;
                    [s,h]=mvmlpc_predict_fast(v3,Q);
                else
                    start=cputime;
                    [s,h]=mvmlpc_infer(v4,Q);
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
        row=[native,v3.gain,v4.gain,a.bytes,b.bytes,fit,fit(1)/fit(2),...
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
