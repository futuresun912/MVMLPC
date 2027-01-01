function bench_codes(file,names,reps)
%BENCH_CODES Compare two estimators of individual codes on the same TT fit.
% Includes query transform, transfer and score contraction. No external PCA,
% fitting, data load or compilation in the prediction timings. These two
% estimators need not agree. Packing must preserve each ridge prediction.
if nargin<1,file='codes.csv';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,reps=4;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,pair,n_train,n_test,full_bytes,packed_bytes,fit_code_cpu,' ...
             'weber_cpu,ridge_cpu,speedup,max_pack_diff,max_transfer_diff\n']);
for s=1:numel(names)
    name=names{s};[X,Y,I,J,T]=mv_data(name,1,true);
    ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
    o=kais_config(name,true,1);
    D=mv_design(ix(I),Y(I,:),ix(J),o);
    ref=mv_train(D,o);query=ix(T);
    t=cputime;
    fullModel=ref;fullModel.opt.transfer='ridge';
    fullModel.codeMap=mv_code_fit(D.X,ref.F{end}(1:end-1,:),o.codeRidge);
    small=mvmlpc_pack(fullModel);fit=cputime-t;
    a=whos('ref');b=whos('small');
    expected=mvmlpc_apply(fullModel,query);
    for k=0:reps
        order=[1 2];if mod(k,2),order=[2 1];end
        for j=order
            if j==1,model=ref;else,model=small;end
            t=cputime;z{j}=mvmlpc_apply(model,query);elapsed(j)=cputime-t;
        end
        err=max(abs(z{2}(:)-expected(:)));assert(err<1e-12);
        if k>0
            fprintf(fid,'%s,%d,%d,%d,%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n',...
                name,k,numel(I),numel(T),a.bytes,b.bytes,fit,elapsed,elapsed(1)/elapsed(2),...
                err,max(abs(z{1}(:)-z{2}(:))));
            fprintf('%s %d, speed %.2f, packed %.3f\n',name,k,elapsed(1)/elapsed(2),b.bytes/a.bytes);
        end
    end
end
end
