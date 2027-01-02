function bench_infer7(file,names,split)
%BENCH_INFER7 Compare V6 tiled inference with fused PRESS inference.
% Run setup_mvmlpc and all optional native builds including build_mv_batch.
% Each comparison uses one model, two frozen copies and six timing pairs.
% Measure raw input through calibrated decisions. Exclude training, I/O,
% model conversion, smoke checks and the warm-up. Use one BLAS thread.
if nargin<1,file='infer7.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,split=1;end
assert(exist('mv_tile_mex','file')==3 && exist('mv_batch_mex','file')==3, ...
    'Run build_mv_infer and build_mv_batch first.');
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,format,n_test,gain,batch_first,calls,tiled_cpu_s,batch_cpu_s,' ...
    'speedup,max_score_diff,decision_changes,strict_diff,strict_changes,acc,auc,macro_f1,micro_f1']);
for pair=1:6,fprintf(fid,',tiled_pair%d,batch_pair%d',pair,pair);end
fprintf(fid,'\n');
tags={'TT','TR','CP'};
for d=1:numel(names)
    name=names{d};
    [X,Y,I,J,T]=mv_data(name,split,true);
    ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
    o=shrink_options(name,split);
    fits=mvmlpc_train_formats(ix(I),Y(I,:),ix(J),Y(J,:),o);
    Q=ix(T);clear X ix
    assert(all(cellfun(@(x)isa(x,'double')&&~issparse(x),Q)));
    calls=max(1,ceil(1200/numel(T)));
    for f=1:numel(tags)
        key=tags{f};m=fits.(key);
        p=mvmlpc_compile(m,true);
        q=mvmlpc_compile(m,true,true);
        assert(q.batch && isequaln(p,rmfield(q,'batch')));
        [a,b]=mvmlpc_infer(p,Q,true);
        [s,h]=mvmlpc_infer(q,Q,true);
        strict=max(abs(a(:)-s(:)));flips=nnz(b~=h);
        assert(strict==0 && flips==0);
        [ref,labels]=mvmlpc_infer(p,Q);
        [s,h]=mvmlpc_infer(q,Q);
        err=max(abs(s(:)-ref(:)));changes=nnz(h~=labels);
        v=mlpc_metrics(Y(T,:),s,h);
        times=zeros(6,2);first=mod(d+f,2);
        copies={p,q};
        for pair=1:6
            order=[1 2];if mod(first+pair-1,2),order=[2 1];end
            for arm=order
                frozen=copies{arm};
                start=cputime;
                for k=1:calls,[s,h]=mvmlpc_infer(frozen,Q);end
                times(pair,arm)=(cputime-start)/calls;
                assert(all(isfinite(s(:))));
                err=max(err,max(abs(s(:)-ref(:))));
                changes=max(changes,nnz(h~=labels));
            end
        end
        assert(err<1e-10 && changes==0);
        cpu=median(times,1);ratio=cpu(1)/cpu(2);
        fprintf(fid,'%s,%d,%s,%d',name,split,key,numel(T));
        fprintf(fid,',%.17g',[p.gain first calls cpu ratio err changes strict flips ...
            v.acc v.auc v.macro v.micro reshape(times',1,[])]);
        fprintf(fid,'\n');
        fprintf('PASS %s %d %s, %.3fx, max score error %.3g\n',name,split,key,ratio,err);
        clear p q m copies frozen
    end
    clear Q fits
end
end
