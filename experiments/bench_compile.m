function bench_compile(file,names,reps)
%BENCH_COMPILE Compare streaming and compiled inference on the same TT fit.
% Each timing includes input checks, mapped features, code estimation and
% decisions. Exclude data loading, external PCA, training and compilation.
if nargin<1,file='compiled_cpu.csv';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,reps=6;end
validateattributes(reps,{'numeric'},{'scalar','positive','integer','finite'});
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,format,n_test,pair,first,calls,gain,one_exp_mex,' ...
    'packed_bytes,compiled_bytes,compile_cpu_s,stream_cpu_s,compiled_cpu_s,' ...
    'speedup,max_score_diff,decision_changes,strict_max_score_diff,strict_changes\n']);
for d=1:numel(names)
    name=names{d};[X,Y,I,J,T]=mv_data(name,1,true);
    ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
    m=mvmlpc_pack(mvmlpc_train(ix(I),Y(I,:),ix(J),Y(J,:),adaptive_options(name,1)));
    Q=ix(T);calls=max(1,ceil(600/numel(T)));
    t=cputime;p=mvmlpc_compile(m);build=cputime-t;
    a=whos('m');b=whos('p');
    kernel=exist('mv_lift_mex','file')==3 && p.fused;
    [strict,H]=mvmlpc_infer(p,Q,true);
    ratio=zeros(1,reps);labels={'stream','compiled'};
    for k=0:reps
        order=[1 2];if mod(k,2)==0,order=fliplr(order);end
        for j=order
            t=cputime;
            if j==1
                for r=1:calls,[s,h]=mvmlpc_predict_fast(m,Q);end
            else
                for r=1:calls,[z,g]=mvmlpc_infer(p,Q);end
            end
            elapsed(j)=(cputime-t)/calls; %#ok<AGROW>
        end
        err=max(abs(s(:)-z(:)));errStrict=max(abs(s(:)-strict(:)));
        assert(err<1e-10 && errStrict<1e-10 && isequal(h,g) && isequal(h,H));
        if k==0,continue;end
        ratio(k)=elapsed(1)/elapsed(2);
        fprintf(fid,'%s,1,TT,%d,%d,%s',name,numel(T),k,labels{order(1)});
        fprintf(fid,',%.15g',[calls m.gain kernel a.bytes b.bytes build elapsed ...
            ratio(k) err nnz(h~=g) errStrict nnz(H~=h)]);
        fprintf(fid,'\n');
    end
    fprintf('%s %.3fx median, %.2f%% fewer model bytes, max error %.3g\n',...
        name,median(ratio),100*(1-b.bytes/a.bytes),err);
end
end
