function bench_predict_fast(file,names,reps)
%BENCH_PREDICT_FAST Paired full-query prediction timings for one fixed fit.
% Compare each estimator against itself, using the same packed model, rule
% and query order. One warmup pair precedes alternating process CPU timings.
% Excludes PCA preprocessing, training, validation, packing and compilation.
if nargin<1,file='predict_fast.csv';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,reps=6;end
validateattributes(reps,{'numeric'},{'scalar','integer','positive','finite'});
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,format,transfer,n_train,n_test,pair,first,calls,' ...
    'rbf_mex,cosine_mex,chain_mex,topk_mex,weber_mex,apply_cpu_s,fast_cpu_s,' ...
    'ratio,apply_chain_bytes,fast_chain_bytes,max_score_diff,decision_changes\n']);
mexes={'mv_rbf_mex','mv_cosine_mex','mv_chain_mex','mv_topk_mex','mv_weber_mex'};
native=cellfun(@(x)exist(x,'file')==3,mexes);
for d=1:numel(names)
    name=names{d};[X,Y,I,J,T]=mv_data(name,1,true);
    ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
    o=kais_config(name,true,1);
    [D,Z]=mv_design(ix(I),Y(I,:),ix(J),o);
    ref=mv_train(D,o);query=ix(T);
    % The chain workspace counts dense projections and boundary states
    % (including the input codes), excluding X, Z, F, S, labels, neighbors,
    % transform buffers, BLAS/MEX scratch and allocator overhead. Not RSS.
    t=cellfun(@(x)size(x,2),ref.F(2:end-1));
    u=ref.shape.r*ref.shape.o;
    refBytes=8*numel(T)*(sum(t)+sum(u));
    fastBytes=8*numel(T)*max(t+u(1:end-1)+u(2:end));
    assert(fastBytes<=refBytes);
    for method={'ridge','weber'}
        m=ref;
        if strcmp(method{1},'ridge')
            m.opt.transfer='ridge';
            m.codeMap=mv_code_fit(D.X,ref.F{end}(1:end-1,:),o.codeRidge);
        end
        m=mvmlpc_pack(m);
        [G,L]=mv_scores(m,Z);m=mv_validate(m,D.Y,Y(J,:),G,L);
        calls=max(1,ceil(600/numel(T)));speed=zeros(reps,1);
        for k=0:reps
            order=[1 2];if mod(k,2),order=[2 1];end
            for j=order
                start=cputime;
                if j==1
                    for a=1:calls,[s,h]=mvmlpc_apply(m,query);end
                else
                    for a=1:calls,[z,g]=mvmlpc_predict_fast(m,query);end
                end
                elapsed(j)=(cputime-start)/calls; %#ok<AGROW>
            end
            err=max(abs(z(:)-s(:)));changed=nnz(h~=g);
            assert(err<1e-10 && changed==0);
            if k==0,continue;end
            speed(k)=elapsed(1)/elapsed(2);first={'apply','fast'};
            fprintf(fid,['%s,1,%s,%s,%d,%d,%d,%s,%d,%d,%d,%d,%d,%d,' ...
                '%.12g,%.12g,%.12g,%d,%d,%.12g,%d\n'],...
                name,o.format,method{1},numel(I),numel(T),k,first{order(1)},...
                calls,native,elapsed,speed(k),refBytes,fastBytes,err,changed);
        end
        fprintf('%s %s, median CPU ratio %.3f, chain byte ratio %.3f\n',...
            name,method{1},median(speed),fastBytes/refBytes);
    end
end
end
