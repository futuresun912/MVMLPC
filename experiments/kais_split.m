function kais_split(name,multi,split,out,subset,budget)
% Reuse design matrices and neighbor lists across all model variants.
% A test row is never passed to the selector or to the fitting code.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<4,out=fullfile(root,'rerun');end
if ~exist(out,'dir'),mkdir(out);end
[o,arms]=kais_config(name,multi,split);
if nargin>=5,arms=subset;end
if nargin>=6,o.maxIter=budget;end
method='MLPC';if multi,method='MVMLPC';end
tag=sprintf('%s_%s_%d',method,name,split);
dest=@(arm)fullfile(out,[tag '_' arm '.mat']);
todo=~cellfun(@(a)exist(dest(a),'file')==2,arms);
if ~any(todo),return;end
lock=fullfile(out,[tag '.lock']);
[ok,info]=mkdir(lock);
if ~ok,error('KAIS:output','Cannot create %s.',lock);end
if ~isempty(info)
    warning('KAIS:busy','Split already in progress. Inspect %s before resuming.',lock);
    return
end
unlock=onCleanup(@()rmdir(lock)); %#ok<NASGU>
[X,Y,I,J,T]=mv_data(name,split,multi);
ix=@(ids)cellfun(@(x)x(ids,:),X,'UniformOutput',false);
t=cputime;
[D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
V=Y(J,:); prep=cputime-t;
U=mv_transform(ix(T),D.maps);
t=cputime; [jv,wv]=mv_neighbors(D.X,Q,o.k);
[jt,wt]=mv_neighbors(D.X,U,o.k);knn=cputime-t;
fprintf('%s design %.3f lookup %.3f\n',tag,prep,knn);
for arm=arms(todo)
    a=arm{1}; opt=o;
    if any(strcmp(a,{'TT','TR','CP'})),opt.format=a;
    elseif any(strcmp(a,{'global','local'})),opt.part=a;
    elseif strcmp(a,'ridge'),opt.penalty='ridge';
    else,opt.p=str2double(a(2));opt.q=str2double(a(3));end
    if a(1)=='p'||strcmp(a,'ridge')
        % Match the starting regularization costs on A+B and on all C.
        state=rng;rng(o.seed,'twister');F=mv_start(D.X,D.Y,o,D.warm);rng(state);
        num=cellfun(@(z)mlpc_penalty(z,o),F);
        den=cellfun(@(z)mlpc_penalty(z,opt),F);
        opt.lambda1=o.lambda1*sum(num(2:end-1))/sum(den(2:end-1));
        opt.lambda2=o.lambda2*sum(num([1 end]))/sum(den([1 end]));
    end
    t=cputime;[m,h]=mv_train(D,opt);fit=cputime-t;
    t=cputime;[gv,lv]=mv_scores(m,Q,jv,wv);
    [m,val]=mv_validate(m,D.Y,V,gv,lv);
    calibration=cputime-t;
    t=cputime;[gt,lt,b]=mv_scores(m,U,jt,wt);
    S=gt+m.gain*lt;H=mlpc_decide(S,m.rule);predict=cputime-t;
    extra=struct();
    if strcmp(a,'TT')
        % Paired interventions. Thresholds are calibrated separately on V.
        extra.fixed=other(D.Y,V,gv+lv,gt+lt);
        extra.noLocal=other(D.Y,V,gv,gt);
        pooled=mean(m.F{end}(1:end-1,:),1)+m.F{end}(end,:)/m.gain;
        vpool=mv_forward(Q,m.F,m.shape,repmat(m.gain*pooled,size(Q{1},1),1));
        tpool=mv_forward(U,m.F,m.shape,repmat(m.gain*pooled,size(U{1},1),1));
        extra.pooled=other(D.Y,V,vpool,tpool);
        if multi
            bv=mv_weber(m.F{end}(1:end-1,:),m.gram,jv,wv);
            additiveV=additive(m,Q,bv);
            additiveT=additive(m,U,b);
            extra.additive=other(D.Y,V,additiveV,additiveT);
        end
        extra.warm=other(D.Y,V,ridge_scores(D.warm,Q),ridge_scores(D.warm,U));
    end
    data=struct('name',name,'method',method,'arm',a,'split',split,'I',I,'J',J,'T',T,...
        'S',S,'H',H,'gt',gt,'lt',lt,'gv',gv,'lv',lv,'extra',extra,'val',val,...
        'rule',m.rule,'gain',m.gain,'h',h,'opt',opt,'parameters',m.parameters,...
        'nonzeros',m.nonzeros,'dense',m.dense,'shape',m.shape,'F',{m.F},...
        'prep',prep,'knn',knn,'fit',fit,'calibration',calibration,'predict',predict);
    metrics=mlpc_metrics(Y(T,:),S,H); data.metrics=metrics;
    fprintf('%s %s fit %.3f gain %.2f val %.3f test %.4f %.4f %.4f %.4f %.4f\n',...
        tag,a,fit,m.gain,val.acc,metrics.acc,metrics.auc,metrics.macro,metrics.micro,metrics.auc_label);
    assert(all(isfinite(S(:)))&&all(diff(h.objective)<=1e-8*max(h.objective(1),1)));
    tmp=[tempname(out) '.mat'];save(tmp,'-struct','data','-v7');
    movefile(tmp,dest(a));
end
end

function z=other(Y,V,A,S)
r=mlpc_calibrate(Y,A,V);z=struct('S',S,'H',mlpc_decide(S,r),'rule',r);
end

function S=additive(m,Z,b)
% Drop order >=2 paths, keeping the full-model trained neighbor coefficients.
n=size(Z{1},1);b=m.F{end}(end,:)+m.gain*b;
W=cellfun(@(z)[zeros(n,size(z,2)-1),ones(n,1)],Z,'UniformOutput',false);
S=(1-numel(Z))*mv_forward(W,m.F,m.shape,b);
for v=1:numel(Z)
    A=W;A{v}=Z{v};S=S+mv_forward(A,m.F,m.shape,b);
end
end

function S=ridge_scores(w,Z)
S=repmat(w.mu,size(Z{1},1),1);
for i=1:numel(Z),S=S+Z{i}*w.W{i}*w.U';end
end
