function bench_infer5(file,names,splits)
%BENCH_INFER5 Compare streamed and tiled inference on identical V4 TT fits.
% Run setup_mvmlpc, build_mvmlpc, build_mv_design and build_mv_infer first.
% Prediction includes raw-view validation, projection, code transfer,
% contraction and binary decisions. Time with a single BLAS thread.
if nargin<1,file='infer5.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,splits=1:5;end
assert(exist('mv_tile_mex','file')==3 && exist('mv_lift_mex','file')==3 && ...
    exist('mv_chain_mex','file')==3,'Build the inference and baseline MEX kernels first.');
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,n_test,format,gain,pair1_first,calls,stream_cpu_s,tiled_cpu_s,' ...
    'speedup,max_score_diff,decision_changes,strict_diff,strict_changes,' ...
    'stream_pair1,tiled_pair1,stream_pair2,tiled_pair2,stream_pair3,tiled_pair3,' ...
    'stream_pair4,tiled_pair4,stream_pair5,tiled_pair5,stream_pair6,tiled_pair6\n']);
tags={'stream','tiled'};first=[1 2];
for d=1:numel(names)
    name=names{d};
    for j=splits
        [X,Y,I,J,T]=mv_data(name,j,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        o=response_options(name,j,'TT');
        m=mvmlpc_train(ix(I),Y(I,:),ix(J),Y(J,:),o);
        U=ix(T);clear X Y ix
        models={mvmlpc_compile(m),mvmlpc_compile(m,true)};
        clear m
        assert(models{2}.fused && models{2}.tiled && ...
            all(cellfun(@(q)isa(q,'double')&&~issparse(q),U)));
        [a,b]=mvmlpc_infer(models{1},U,true);
        [s,h]=mvmlpc_infer(models{2},U,true);
        strict=max(abs(a(:)-s(:)));flips=nnz(b~=h);
        assert(strict==0 && flips==0);
        [ref,labels]=mvmlpc_infer(models{1},U);
        calls=max(1,ceil(1500/numel(T)));
        times=zeros(6,2);diff=0;changes=0;
        for k=0:6
            order=first;if mod(k,2)==0,order=fliplr(order);end
            for t=order
                p=models{t};
                start=cputime;
                for f=1:calls,[s,h]=mvmlpc_infer(p,U);end
                elapsed=(cputime-start)/calls;
                if k>0,times(k,t)=elapsed;end
                assert(all(isfinite(s(:))));
                diff=max(diff,max(abs(s(:)-ref(:))));
                changes=max(changes,nnz(h~=labels));
            end
        end
        assert(diff<1e-10 && changes==0);
        cpu=median(times,1);ratio=cpu(1)/cpu(2);
        fprintf(fid,'%s,%d,%d,TT,%.17g,%s',name,j,numel(T),p.gain,tags{first(1)});
        fprintf(fid,',%.17g',[calls cpu ratio diff changes strict flips reshape(times',1,[])]);
        fprintf(fid,'\n');
        fprintf('%s TT %d, ratio %.3fx, max score error %.3g\n',name,j,ratio,diff);
        first=fliplr(first);
        clear U models
    end
end
end
