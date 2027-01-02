function bench_fit6(file,names,split)
%BENCH_FIT6 Compare V5 screened training with and without cached sweeps.
% Share the V5 feature design. Use two opposite-order timing pairs per
% configuration and check calibration and test scores outside the timer.
if nargin<1,file='fit6.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,split=1;end
native=exist('mv_sweep','file')==3;
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,format,native,v6_first,fit5_s1,fit6_s1,fit5_s2,fit6_s2,'...
    'speedup,trials,v5_screened,v6_screened,reused,objective_diff,score_diff,flips,gain\n']);
for d=1:numel(names)
    name=names{d};o=press_options(name,split,'TT');o.fastFit=true;
    [X,Y,I,J,T]=mv_data(name,split,true);
    ix=@(ii)cellfun(@(x)x(ii,:),X,'UniformOutput',false);
    [D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
    U=ix(T);clear X ix
    order=[1 2];
    for fmt={'TT','TR','CP'}
        o.format=fmt{1};tim=zeros(2,2);
        for rep=1:2
            run=order;if rep==2,run=fliplr(run);end
            for j=run
                o.fastSweep=j==2;
                start=cputime;
                [m{j},h{j}]=mv_train(D,o); %#ok<AGROW>
                tim(rep,j)=cputime-start;
            end
            assert(isequal(h{1}.steps,h{2}.steps)&&isequal(h{1}.trials,h{2}.trials));
            assert(isequal(h{1}.objective,h{2}.objective)&&isequal(m{1}.F,m{2}.F));
        end
        for j=1:2
            [G,L]=mv_scores(m{j},Q);
            z=mv_validate(m{j},D.Y,Y(J,:),G,L);
            [s{j},p{j}]=mvmlpc_predict_fast(z,U); %#ok<AGROW>
        end
        delta=max(abs(s{1}(:)-s{2}(:)));flips=nnz(p{1}~=p{2});
        assert(delta==0&&flips==0);
        ratio=sum(tim(:,1))/sum(tim(:,2));
        row=[native order(1)==2 reshape(tim',1,[]) ratio sum(h{1}.trials(:)) ...
            h{1}.screened h{2}.screened h{2}.reused ...
            max(abs(h{1}.objective-h{2}.objective)) delta flips z.gain];
        fprintf(fid,'%s,%d,%s',name,split,o.format);
        fprintf(fid,',%.17g',row);fprintf(fid,'\n');
        fprintf('%s %d %s CPU %.3fx, screened %d, reused %d\n',...
            name,split,o.format,ratio,h{2}.screened,h{2}.reused);
        clear m h z
        order=fliplr(order);
    end
end
end
