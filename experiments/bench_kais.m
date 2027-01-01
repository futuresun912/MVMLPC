function bench_kais(outfile,pairs)
% Compare the same TT objective, step sizes, ranking, k and stopping tolerance.
% Record map preparation separately. Both arms reuse the same design matrices.
if nargin<1,outfile='bench.csv';end
if nargin<2,pairs=6;end
fid=fopen(outfile,'w');assert(fid>=0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,pair,prep_cpu,ref_fit,fast_fit,ref_valid,fast_valid,ref_predict,fast_predict,fit_ratio,predict_ratio,core_ratio,with_prep_ratio,max_score_diff,max_core_diff,different_decisions\n');
for name={'emotions','plant','scene','pascal07'}
    nm=name{1};
    [X,Y,I,J,T]=mv_data(nm,1,true);
    ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
    [o,~]=kais_config(nm,true,1);
    t=cputime;[D,V]=mv_design(ix(I),Y(I,:),ix(J),o);U=mv_transform(ix(T),D.maps);prep=cputime-t;
    % Exercise the two paths before timed runs. Bound six-view timings.
    reps=pairs;if numel(X)>3,reps=min(pairs,4);end
    for k=0:reps
        if mod(k,2)==1, ord=[1 2];else,ord=[2 1];end
        for j=ord
            fast=(j==2);o.cache=fast;o.fastProx=fast;
            t=cputime;[m,h]=mv_train(D,o);a(j)=cputime-t;
            t=cputime; [ids,w]=mv_neighbors(D.X,V,o.k,fast);
            [G,L]=readout(m,V,ids,w,fast);
            [m,~]=mv_validate(m,D.Y,Y(J,:),G,L);b(j)=cputime-t;
            t=cputime;
            [index{j},weights]=mv_neighbors(D.X,U,o.k,fast);
            B=m.F{end};loc=mv_weber(B(1:end-1,:),m.gram,index{j},weights,fast);
            S{j}=mv_forward(U,m.F,m.shape,B(end,:)+m.gain*loc);
            H{j}=mlpc_decide(S{j},m.rule);p(j)=cputime-t;
            F{j}=m.F;obj{j}=h.objective;
        end
        err=max(abs(S{1}(:)-S{2}(:)));
        ferr=max(cellfun(@(x,y)max(abs(x(:)-y(:))),F{1},F{2}));
        diffH=nnz(H{1}~=H{2});
        assert(isequal(index{1},index{2}) && diffH==0 && err<1e-8 && ferr<1e-8);
        assert(max(abs(obj{1}-obj{2}))<1e-8*max(1,obj{1}(1)));
        total=a+b+p;
        if k>0
            fprintf(fid,'%s,%d',nm,k);
            fprintf(fid,',%.12g',[prep,a,b,p,a(1)/a(2),p(1)/p(2),total(1)/total(2),...
                (prep+total(1))/(prep+total(2)),err,ferr,diffH]);fprintf(fid,'\n');
            fprintf('%s %d fit %.2f predict %.2f core %.2f err %.3g\n',nm,k,a(1)/a(2),p(1)/p(2),total(1)/total(2),err);
        end
    end
end
end
function [G,L]=readout(m,Z,idx,w,fast)
B=m.F{end};u=mv_weber(B(1:end-1,:),m.gram,idx,w,fast);
G=mv_forward(Z,m.F,m.shape,repmat(B(end,:),size(Z{1},1),1));
L=mv_forward(Z,m.F,m.shape,u);
end
