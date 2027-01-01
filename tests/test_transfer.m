function test_transfer(outfile,v10dir)
%TEST_TRANSFER Check search, weighted medians, degeneracy, V10, and speed.
% test_transfer() needs no data or MEX. Supply a CSV path to time transfer
% with real features and fixed simulated coefficients. An optional second
% argument points to the earlier MLPC/multiview directory for a direct check.
saved=rng; guard=onCleanup(@()rng(saved)); %#ok<NASGU>
rng(90021,'twister')
% Signs can cancel between views. Clip only after composing and ranking.
X={[-1;0;1;-1;-1;1],sparse([-1;1;1;-1;1;-1])};
Q={[1;0;-1],sparse([1;1;1])};
[i,w]=mv_neighbors(X,Q,7);
assert(isequal(i,[1 3 4 2 5 6;1:6;5 6 2 1 3 4]));
assert(norm(w-[1 1 1 0 0 0; zeros(1,6);1.5 1.5 0 0 0 0]/3,'fro')<1e-14);
[one,u]=mv_neighbors({1},{[-1;0;1]},5);
assert(isequal(one,ones(3,1)) && isequal(u,[0;0;1]));
B=[0 0;1 0;0 1;1 1];
[a,steps]=mv_weber(B,eye(2),[1:4;1:4;1:4],[1 1 1 1;0 0 0 0;1 2 6 1]);
assert(norm(a-[.5 .5;0 0;0 1],'fro')<1e-12 && isequal(steps,[1;0;0]));
assert(isequal(mv_weber(B,zeros(2),[2 3 4],[1 2 3]),B(2,:)));
assert(isequal(mv_weber(B,diag([0 1]),[1 2 3 4],[2 2 1 1]),B(1,:)));
% At a non-optimal coincident centroid, use the modified Weiszfeld step.
[p,~]=mv_weber([-3;0;1],1,[1 2 3],[.2 .2 .6]);
assert(abs(p-1)<1e-12);
assert(isempty(mv_weber(ones(3,2),eye(2),zeros(0,2),zeros(0,2))));
check_error(@()mv_neighbors({ones(2,1)},{ones(3,2)},1));
check_error(@()mv_weber(B,eye(2),[1 5],[1 1]));
check_error(@()mv_weber(B,eye(2),[1 2],[-1 1]));
if nargin>=2 && ~isempty(v10dir)
    old=path; restore=onCleanup(@()path(old)); %#ok<NASGU>
    addpath(v10dir,'-begin');
    assert(strcmp(fileparts(which('mvmlpc_predict')),v10dir), ...
        'Pass an absolute V10 directory without a trailing slash.');
end
maxerr=0; differentSteps=0;
for r=[1 6 20]
    X={randn(64,9),sparse(randn(64,5))};
    Q={randn(51,9),sparse(randn(51,5))};
    for v=1:2
        X{v}(4,:)=X{v}(3,:);
        Q{v}(1,:)=0; Q{v}(2,:)=X{v}(3,:);
    end
    B=randn(64,r); B(4,:)=B(3,:); A=randn(r); M=A'*A;
    for k=[1 2 5 11 12 33]
        [ix,w]=mv_neighbors(X,Q,k);
        [ix0,w0]=mv_neighbors(X,Q,k,false);
        assert(isequal(ix,ix0)&&max(abs(w(:)-w0(:)))<1e-12);
        [l,s]=mv_weber(B,M,ix,w);
        [l0,s0]=mv_weber(B,M,ix,w,false);
        assert(~any(l(1,:))&&all(s<=200));
        err=max(abs(l(:)-l0(:))); assert(err<1e-8);
        maxerr=max(maxerr,err); differentSteps=differentSteps+nnz(s~=s0);
        if nargin>=2 && ~isempty(v10dir)
            opt=struct('k',k,'cache',true);
            cores={ones(2,1),ones(9,1),ones(5,r),[B;zeros(1,r)]};
            m=struct('views',{X},'cores',{cores},'dimensions',[9 5],...
                'ranks',[1 1 r],'metric',M,'options',opt);
            [~,d]=mvmlpc_predict(m,Q);
            assert(isequal(d.neighbors,ix0)&&isequal(d.weights,w0));
            assert(max(abs(d.coefficients(:)-l0(:)))<1e-11);
        end
    end
end
fprintf('PASS transfer. Native search %d, native Weber %d, max error %.3g, changed stops %d.\n',...
    exist('mv_topk_mex','file')==3,exist('mv_weber_mex','file')==3,maxerr,differentSteps);
if nargin>0 && ~isempty(outfile), benchmark(outfile); end
end

function check_error(f)
ok=false;
try, f(); catch e, ok=strncmp(e.identifier,'MVMLPC:',7); end
assert(ok,'Invalid transfer inputs were accepted.');
end

function benchmark(outfile)
% A transfer-only microbenchmark. Use the real input matrices, appending
% one constant per view. Simulated TT cores fix the metric and readout.
% Timing excludes the forward readout and construction of the Gram matrix.
% Process CPU seconds are paired by split and measurement cycle.
root=fileparts(fileparts(mfilename('fullpath')));
names={'emotions','plant','scene','yahoo8'};
if ~exist(fullfile(root,'data','yahoo8.mat'),'file'),names=names(1:3);end
dims={[64 8],[20 20 400],[147 147],[5039 5297]};
fid=fopen(outfile,'w'); assert(fid>=0);
closefile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['data,seed,ntrain,nquery,views,rank,k,native_topk,native_weber,native_sparse_cross,pair,first,' ...
    'ref_search_cpu_s,fast_search_cpu_s,ref_weber_cpu_s,fast_weber_cpu_s,' ...
    'search_speedup,weber_speedup,transfer_speedup,max_weight_error,max_coef_error,' ...
    'max_score_error,different_ids,different_stops\n']);
for h=1:numel(names)
    seed=95100+h;
    rng(seed,'twister');
    d=load(fullfile(root,'data',[names{h},'.mat']),'X','Y');
    views=d.X; n=size(d.Y,1); L=size(d.Y,2); V=numel(dims{h});
    if ~iscell(views), views=mat2cell(views,n,dims{h}); end
    order=randperm(n); tr=order(1:round(.6*n)); test=order(round(.8*n)+1:end);
    X=cell(1,V); Q=cell(1,V); F=cell(1,V+2);
    r=[min(6,L),repmat(8,1,V-1),20];
    c=struct('cp',false,'o',1,'r',r);
    F{1}=randn(L,r(1))/sqrt(r(1));
    for v=1:V
        assert(isequal(size(views{v}),[n,dims{h}(v)]));
        A=[double(views{v}),ones(n,1)];
        X{v}=A(tr,:); Q{v}=A(test,:);
        F{v+1}=randn(size(A,2),r(v)*r(v+1))/sqrt(r(v+1)*size(A,2));
    end
    B=randn(numel(tr),r(end)); F{end}=[B;zeros(1,r(end))];
    M=mv_gram(F,c); ratios=zeros(6,3);
    for rep=0:6
        modes=1:2; if mod(rep,2), modes=2:-1:1; end
        for a=modes
            start=cputime;
            [index{a},w{a}]=mv_neighbors(X,Q,5,a==2); %#ok<AGROW>
            search(a)=cputime-start; %#ok<AGROW>
            start=cputime;
            [z{a},it{a}]=mv_weber(B,M,index{a},w{a},a==2); %#ok<AGROW>
            weber(a)=cputime-start; %#ok<AGROW>
        end
        dz=max(abs(z{1}(:)-z{2}(:))); dw=max(abs(w{1}(:)-w{2}(:)));
        s1=mv_forward(Q,F,c,z{1}); s2=mv_forward(Q,F,c,z{2});
        ds=max(abs(s1(:)-s2(:)));
        mism=nnz(index{1}~=index{2}); changes=nnz(it{1}~=it{2});
        assert(mism==0&&dw<1e-12&&dz<1e-8&&ds<1e-8);
        if rep==0, continue; end
        ratios(rep,:)=[search(1)/search(2),weber(1)/weber(2),...
            (search(1)+weber(1))/(search(2)+weber(2))];
        first={'reference','fast'};
        fprintf(fid,['%s,%d,%d,%d,%d,%d,5,%d,%d,%d,%d,%s,' ...
            '%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%d\n'],...
            names{h},seed,numel(tr),numel(test),V,r(end),exist('mv_topk_mex','file')==3,...
            exist('mv_weber_mex','file')==3,...
            issparse(X{1}) && exist('mv_cross_mex','file')==3,rep,first{modes(1)},search,weber,...
            ratios(rep,:),dw,dz,ds,mism,changes);
    end
    fprintf('%s median CPU ratios: search %.3g, Weber %.3g, total %.3g\n',...
        names{h},median(ratios,1));
end
end
