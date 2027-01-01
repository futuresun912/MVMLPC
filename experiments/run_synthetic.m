function rows=run_synthetic(csvfile,seeds,protocols)
%RUN_SYNTHETIC Reconstructed Figure 3 with one observation per individual.
%   run_synthetic() writes results/synthetic.csv. For a quick in-memory
%   check use r=run_synthetic('',71001). Each seed generates paired
%   exclusive and Frobenius fits for both panels, all from dense starts.
%   Protocol 1 uses the Figure 3 lambda and 1000-sweep cap. Protocol 2
%   separately compares both penalties at matched initial costs under a
%   200-sweep budget. Cost is 10% of observed response energy, split
%   one third to C and two thirds to A and B together. This diagnostic
%   tests sensitivity to scaling. The initial regression loss is identical
%   between arms. Both arms are retained regardless of their fit.
%   After a scale pilot on seed 70001, the protocol was fixed for seeds
%   71001-71010. The visible band repeats over feature slices. Original
%   realizations were unavailable. No ground-truth mask is passed to fitting.
%
%   Probe errors use effective maps rather than a particular latent basis.
%   For fresh N(0,I) features on the SAME people, squared relative error
%   in the maps is the ratio of expected squared response errors to signal
%   power. It does not measure inductive transfer to unseen people.
%   Zero fractions refer to exact zeros. Since TT bases permit invertible
%   changes of coordinates, no latent-entry matching is assumed. We report
%   group support (any nonzero in a row) and support in the effective map.
%   Local B rows additionally depend on the local/global split.
if nargin<1
    root=fileparts(fileparts(mfilename('fullpath')));
    csvfile=fullfile(root,'results','synthetic.csv');
end
if nargin<2,seeds=71001:71010;end
if nargin<3,protocols=[1 2];end
validateattributes(protocols,{'numeric'},{'vector','integer','nonempty','>=',1,'<=',2});
validateattributes(seeds,{'numeric'},{'nonempty','vector','integer','nonnegative','<=',2^32-10001});
saved=rng; restore=onCleanup(@()rng(saved)); %#ok<NASGU>
rows=struct([]); arms={'exclusive','ridge'}; lambda=[1e-3 1e-8];
for seed=double(seeds(:))'
    for panel=1:2
        [X,Y,T]=make_case(seed,panel);
        truth=maps(T);
        % The true A, B and support are used only in this oracle diagnostic.
        % Each feature has the same active edges. One feature vector gives
        % at most rank(H_i) linearly independent scalar observations of C.
        [a,b]=find(reshape(T{2}(1,:)~=0,11,12));
        bound=0;
        for i=1:size(X,1)
            H=T{1}(:,a).*(T{3}(i,b)+T{3}(end,b));
            bound=bound+rank(H);
        end
        opt=mv_options(struct('rank',[11 12],'warm',false,'format','TT',...
            'lambda1',lambda(panel),'lambda2',lambda(panel),...
            'maxIter',1000,'tol',1e-4,'seed',seed+10000,'fastProx',false));
        rng(opt.seed,'twister');
        [init,c]=mv_start({X},Y,opt,[]);
        assert(all(cellfun(@(x)nnz(x)==numel(x),init)));
        for protocol=protocols(:)'
          for j=1:2
            opt.penalty=arms{j};
            opt.p=3-panel; opt.q=opt.p;
            if j==2,opt.p=2;opt.q=2;end
            cost=cellfun(@(u)mlpc_penalty(u,opt),init);
            if protocol==1
                opt.lambda1=lambda(panel);opt.lambda2=lambda(panel);opt.maxIter=1000;
            else
                scale=.10*norm(Y,'fro')^2;
                opt.lambda1=scale/(3*cost(2));
                opt.lambda2=2*scale/(3*(cost(1)+cost(3)));
                opt.maxIter=200;
            end
            lam=[opt.lambda2,opt.lambda1,opt.lambda2];
            [F,h]=mv_optimize({X},Y,init,c,opt);
            objective=h.objective;
            assert(all(isfinite(objective)) && all(diff(objective)<=1e-10*max(1,objective(1:end-1))));
            if protocol==2
                assert(abs(sum(lam.*cost)-scale)<=1e-12*max(1,scale));
            end
            W=maps(F);
            fitted=apply(W,X);
            explicit=sum((fitted(:)-Y(:)).^2)+sum(lam.*cellfun(@(u)mlpc_penalty(u,opt),F));
            assert(abs(explicit-objective(end))<=1e-9*max(1,objective(end)));
            pooled=repmat(mean(W,1),size(W,1),1);
            r=struct('seed',seed,'panel',panel,'penalty',opt.penalty,...
                'protocol',protocol,'p',opt.p,'q',opt.q,'lambda1',opt.lambda1,'lambda2',opt.lambda2,...
                'initial_penalty',sum(lam.*cost),'max_iter',opt.maxIter,'iterations',h.iterations,...
                'converged',double(h.relativeChange<=opt.tol),...
                'objective_start',objective(1),'objective_end',objective(end),...
                'train_rel_rmse',norm(fitted-Y,'fro')/norm(Y,'fro'),...
                'probe_rel_rmse',norm(W-truth,'fro')/norm(truth,'fro'),...
                'pooled_rel_rmse',norm(pooled-truth,'fro')/norm(truth,'fro'),...
                'map_support_f1',support_f1(W~=0,truth~=0),...
                'C_active_parameters',nnz(T{2}),'C_rank_upper',bound);
            keys={'A','C','B'};
            for u=1:3
                key=keys{u}; pos=any(F{u}~=0,2); target=any(T{u}~=0,2);
                r.([key '_truth_zero'])=1-nnz(T{u})/numel(T{u});
                r.([key '_zero'])=h.zero(u);
                r.([key '_truth_group_zero'])=1-mean(target);
                r.([key '_group_zero'])=1-mean(pos);
                r.([key '_group_support_f1'])=support_f1(pos,target);
                r.([key '_within_zero'])=1-nnz(F{u})/max(1,nnz(pos)*size(F{u},2));
                if ~any(pos),r.([key '_within_zero'])=NaN;end
            end
            if isempty(rows),rows=r;else,rows(end+1)=r;end %#ok<AGROW>
          end
        end
    end
end
if ~isempty(csvfile)
    folder=fileparts(csvfile);
    if ~isempty(folder)&&~isfolder(folder),mkdir(folder);end
    [fid,msg]=fopen(csvfile,'w');
    if fid<0,error('MV:write','%s',msg);end
    closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
    names=fieldnames(rows);
    fprintf(fid,'%s\n',strjoin(names',','));
    for i=1:numel(rows)
        r=rows(i);
        fprintf(fid,'%d,%d,%s',r.seed,r.panel,r.penalty);
        for j=4:numel(names),fprintf(fid,',%.16g',r.(names{j}));end
        fprintf(fid,'\n');
    end
end
end

function [X,Y,T]=make_case(seed,panel)
rng(seed,'twister');
A=false(40,11);B=false(40,12);
for i=1:40
    block=floor((i-1)/8);
    A(i,2*block+(1:3))=true;
    pair=2*min(block,4-block)+(1:2);
    B(i,[pair,13-pair])=true;
end
if panel==2
    A([9:16,25:32],:)=false;B(17:24,:)=false;
end
C=repmat(reshape(abs((1:11)'-(1:12))<=1,1,[]),40,1);
A=A.*randn(size(A));B=B.*randn(size(B));C=C.*randn(size(C));
T={A,C,B};
X=randn(39,40);Y=apply(maps(T),X)+0.1*randn(39,40);
end

function W=maps(F)
% Explicit coefficient matrices are affordable for this small audit only.
C=permute(reshape(F{2},40,11,12),[2,1,3]);
basis=reshape(F{1}*reshape(C,11,[]),[],12);
W=(F{3}(1:end-1,:)+F{3}(end,:))*basis';
end

function y=apply(W,X)
y=sum(reshape(W,39,40,40).*reshape(X,39,1,40),3);
end

function v=support_f1(x,y)
v=2*nnz(x&y)/max(1,nnz(x)+nnz(y));
end
