function scene_sparsity(outfile,maxIter,lambdas,penalties)
%SCENE_SPARSITY Matched dense-start TT diagnostic for Figures 5 and 6.
% Run setup_mvmlpc; scene_sparsity('scene_sparsity.csv').
% To repeat the long exclusive runs use
% scene_sparsity('scene_long.csv',1000,[1 10],{'exclusive'})
% Use the first fixed training partition only. Two original 147-feature
% views plus a constant channel are used instead of estimating a PCA basis.
% The Figure 6 ranks and lambdas are fixed. Both penalties share exactly
% the same random starting cores and nominal lambdas. Initial costs differ.
% This is an iteration-capped training diagnostic, not a test comparison.
if nargin<1, outfile='scene_sparsity.csv'; end
if nargin<2, maxIter=100; end
if nargin<3, lambdas=[1 10]; end
if nargin<4, penalties={'exclusive','ridge'}; end
validateattributes(lambdas,{'numeric'},{'vector','positive','real','finite','nonempty'});
assert(iscell(penalties) && ~isempty(penalties) && all(ismember(penalties(:),{'exclusive','ridge'})));
state=rng; cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
[V,Y,I]=mv_data('scene',1,true);
Y=Y(I,:); n=numel(I);
X=cellfun(@(x)[x(I,:),ones(n,1)],V,'UniformOutput',false);
assert(isequal(cellfun(@(x)size(x,2),X),[148 148]));
opt=mv_options(struct('rank',[5 74 20],'format','TT','seed',41101,...
    'mode','linear','warm',false,'maxIter',maxIter,'tol',1e-4));
rng(opt.seed,'twister');
[initial,c]=mv_start(X,Y,opt,[]);
assert(all(cellfun(@(x)nnz(x)==numel(x),initial)));
order=[1 4 2 3]; % A, B including the global row, C1, C2
fid=fopen(outfile,'w'); assert(fid>=0);
closefile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,ntrain,seed,rank1,rank2,rank3,lambda1,lambda2,penalty,' ...
    'cap,iterations,tolerance,relative_change,initial_objective,final_objective,' ...
    'max_step_increase,training_sse,penalty_value,training_cpu_s,' ...
    'zeros_A,zeros_B,zeros_C1,zeros_C2,active_A,active_B,active_C1,active_C2,' ...
    'nnz_A,nnz_B,nnz_C1,nnz_C2,total_A,total_B,total_C1,total_C2\n']);
for lambda=lambdas(:)'
    opt.lambda1=lambda; opt.lambda2=lambda;
    for type=reshape(penalties,1,[])
        opt.penalty=type{1};
        start=cputime;
        [F,h]=mv_optimize(X,Y,initial,c,opt); elapsed=cputime-start;
        obj=h.objective;
        assert(all(isfinite(obj)) && all(diff(obj)<=0),'Objective increased.');
        score=mv_forward(X,F,c,F{end}(1:n,:)+F{end}(end,:));
        sse=sum((score(:)-Y(:)).^2);
        reg=lambda*sum(cellfun(@(z)mlpc_penalty(z,opt),F));
        assert(abs(sse+reg-obj(end))<=1e-10*max(1,obj(end)));
        count=cellfun(@nnz,F(order)); total=cellfun(@numel,F(order));
        active=cellfun(@(z)nnz(any(z~=0,2))/size(z,1),F(order));
        zero=1-count./total;
        fprintf(fid,['scene,1,%d,%d,%d,%d,%d,%.12g,%.12g,%s,%d,%d,%.12g,%.12g,' ...
            '%.16g,%.16g,%.12g,%.16g,%.16g,%.12g,' ...
            '%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,' ...
            '%d,%d,%d,%d,%d,%d,%d,%d\n'],...
            n,opt.seed,c.r,lambda,lambda,opt.penalty,maxIter,h.iterations,opt.tol,...
            h.relativeChange,obj(1),obj(end),max([0;diff(obj)]),sse,reg,elapsed,...
            zero,active,count,total);
        fprintf('%s lambda %g sweeps %d CPU %.3g SSE %.7g zeros %.4f %.4f %.4f %.4f\n',...
            opt.penalty,lambda,h.iterations,elapsed,sse,zero);
    end
end
end
