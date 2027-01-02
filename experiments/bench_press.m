function bench_press(file,names,splits,reverse)
%BENCH_PRESS Compare V4 TT and accelerated V5 TT on 60/20/20 splits.
% Fit through validation, packing and freezing. Time full-batch inference
% with alternating warm runs and a single BLAS thread. No disk access,
% image PCA, MEX builds or evaluation metrics are included in timings.
if nargin<1,file='press_cpu.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
if nargin<4,reverse=false;end
validateattributes(reverse,{'logical'},{'scalar'});
kernels={'mv_chain_mex','mlpc_prox_v8_mex','mlpc_counts_v11_mex',...
    'mv_rbf_mex','mv_sym_mex','mv_lift_mex','mv_tile_mex'};
native=cellfun(@(x)exist(x,'file')==3,kernels);
assert(all(native),'Run build_mvmlpc, build_mv_design and build_mv_infer first.');
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,n_train,n_validation,n_test,fit_first,pair1_first,' ...
    'chain_mex,prox_mex,counts_mex,rbf_mex,sym_mex,lift_mex,tile_mex,' ...
    'v4_gain,v5_gain,v4_bytes,v5_bytes,v4_fit_cpu_s,v5_fit_cpu_s,fit_speedup,' ...
    'v4_predict_cpu_s,v5_predict_cpu_s,predict_speedup,v5_max_score_diff,v5_decision_changes,' ...
    'v4_pair1_s,v5_pair1_s,v4_pair2_s,v5_pair2_s,' ...
    'v4_pair3_s,v5_pair3_s,v4_pair4_s,v5_pair4_s,acc,auc,macro_f1,micro_f1\n']);
tags={'v4','v5'};order=[1 2];
if reverse,order=fliplr(order);end
for d=1:numel(names)
    name=names{d};
    for split=splits
        [X,Y,I,J,T]=mv_data(name,split,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        A=ix(I);B=ix(J);Q=ix(T);R=Y(I,:);V=Y(J,:);
        clear ix X
        opts={response_options(name,split,'TT'),press_options(name,split,'TT')};
        opts{2}.fastFit=true;
        fit=zeros(1,2);
        for j=order
            start=cputime;
            m=mvmlpc_pack(mvmlpc_train(A,R,B,V,opts{j}));
            if j==1
                v4=mvmlpc_compile(m);
            else
                ref=m;v5=mvmlpc_compile(ref,true);
            end
            fit(j)=cputime-start;
        end
        clear A B R V m
        assert(v5.tiled && v5.fused && all(cellfun(@(q)isa(q,'double')&&~issparse(q),Q)));
        a=whos('v4');b=whos('v5');
        [expected,labels]=mvmlpc_predict_fast(ref,Q);
        times=zeros(4,2);err=0;changed=0;
        for k=0:4
            run=order;if mod(k,2)==0,run=fliplr(run);end
            for j=run
                if j==1
                    start=cputime;
                    [s,h]=mvmlpc_infer(v4,Q);
                else
                    start=cputime;
                    [s,h]=mvmlpc_infer(v5,Q);
                end
                elapsed=cputime-start;
                if k>0,times(k,j)=elapsed;end
                if j==2
                    err=max(err,max(abs(expected(:)-s(:))));
                    changed=max(changed,nnz(labels~=h));
                    assert(all(isfinite(s(:))) && err<1e-10 && changed==0);
                    if k==4,scores=s;decisions=h;end
                end
            end
        end
        metrics=mlpc_metrics(Y(T,:),scores,decisions);
        pred=median(times,1);
        row=[native,v4.gain,v5.gain,a.bytes,b.bytes,fit,fit(1)/fit(2),...
            pred,pred(1)/pred(2),err,changed,reshape(times',1,[]),...
            metrics.acc metrics.auc metrics.macro metrics.micro];
        fprintf(fid,'%s,%d,%d,%d,%d,%s,%s',name,split,numel(I),numel(J),...
            numel(T),tags{order(1)},tags{order(1)});
        fprintf(fid,',%.17g',row);fprintf(fid,'\n');
        fprintf('%s %d, fit %.3fx, prediction %.3fx, max score error %.3g\n',...
            name,split,fit(1)/fit(2),pred(1)/pred(2),err);
        order=fliplr(order);
    end
end
end
