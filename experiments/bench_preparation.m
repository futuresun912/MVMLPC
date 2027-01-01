function bench_preparation(outfile,pairs,names)
%BENCH_PREPARATION Paired CPU times for training and applying view transforms.
% Run from the repository root after setup_mvmlpc. Uses the first split.
% Both paths fit the same PCA and landmarks. Only the reference recomputes
% the training transform. Fixed reductions come from the shared GCV fit.
% GCV, downstream fitting, file I/O and external image PCA are excluded.
if nargin<1,outfile='preparation.csv';end
if nargin<2,pairs=4;end
if nargin<3,names={'emotions','plant','scene','pascal07'};end
validateattributes(pairs,{'numeric'},{'integer','positive','scalar'});
saved=rng;guard=onCleanup(@()rng(saved)); %#ok<NASGU>
fid=fopen(outfile,'w');assert(fid>=0);closefile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,pair,ntrain,nquery,ref_prepare,fast_prepare,ref_query,fast_query,' ...
    'prepare_ratio,query_ratio,ref_map_bytes,fast_map_bytes,max_training_diff,max_query_diff\n']);
for key=names
    name=key{1};o=kais_config(name,true,1);
    [X,Y,I,J,T]=mv_data(name,1,true);
    ix=@(ids)cellfun(@(a)a(ids,:),X,'UniformOutput',false);
    A=ix(I);Q=ix(T);labels=Y(I,:);
    D=mv_design(A,labels,ix(J),o);
    for k=0:pairs
        order=[1 2];if mod(k,2)==0,order=[2 1];end
        for j=order
            rng(o.seed,'twister');
            t=cputime;
            [Z{j},maps]=mv_prepare(A,labels,o.mode,j==2);
            for v=1:numel(maps)
                R=D.maps{v}.reduce;
                if j==1,maps{v}.reduce=R;
                else,maps{v}=mv_compact_map(maps{v},R);end
            end
            prep(j)=cputime-t;
            t=cputime;
            U{j}=mv_transform(Q,maps);
            query(j)=cputime-t;
            info=whos('maps');bytes(j)=info.bytes;
        end
        distance=@(a,b)max(cellfun(@(x,y)max(abs(x(:)-y(:))),a,b));
        e=distance(Z{1},Z{2});f=distance(U{1},U{2});
        assert(e<1e-10 && f<1e-9);
        if k>0
            fprintf(fid,'%s,%d,%d,%d',name,k,numel(I),numel(T));
            fprintf(fid,',%.12g',[prep,query,prep(1)/prep(2),query(1)/query(2),bytes,e,f]);
            fprintf(fid,'\n');
            fprintf('%s %d prepare %.3fx, query %.3fx, errors %.3g %.3g\n',name,k,prep(1)/prep(2),query(1)/query(2),e,f);
        end
    end
end
end
