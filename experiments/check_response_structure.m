function check_response_structure(file,names,splits,options)
%CHECK_RESPONSE_STRUCTURE Isolate TT regularization and high-order paths.
% For V5 use check_response_structure('press_structure.csv',[],[],@press_options).
% Use 60/20/20 throughout. Measure full fitted cores before any packing.
if nargin<1,file='response_structure.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
if nargin<4,options=@response_options;end
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,penalty,lambda1,lambda2,initial_objective,final_objective,' ...
    'sweeps,a_size,a_nnz,b_size,b_nnz,c_size,c_nnz,rows,active_rows,gain,' ...
    'acc,auc,macro_f1,micro_f1,additive_acc,additive_auc,additive_macro_f1,additive_micro_f1\n']);
for d=1:numel(names)
    name=names{d};
    for k=splits
        o=options(name,k,'TT');
        if o.pressCodes,o.fastFit=true;end
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        [D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
        U=mv_transform(ix(T),D.maps);
        clear ix X
        % Match initial regularization costs on all views and on A+B.
        rng(o.seed,'twister');F=mv_start(D.X,D.Y,o,D.warm);
        assert(all(cellfun(@(f)nnz(f)==numel(f),F)));
        alt=o;alt.penalty='ridge';
        num=cellfun(@(f)mlpc_penalty(f,o),F);
        den=cellfun(@(f)mlpc_penalty(f,alt),F);
        alt.lambda1=o.lambda1*sum(num(2:end-1))/sum(den(2:end-1));
        alt.lambda2=o.lambda2*sum(num([1 end]))/sum(den([1 end]));
        for opt={o,alt}
            a=opt{1};[m,h]=mv_train(D,a);
            if strcmp(a.penalty,'exclusive'),initial=h.objective(1);end
            assert(abs(h.objective(1)-initial)<=1e-10*max(initial,1));
            assert(all(diff(h.objective)<=1e-8));
            [G,L,b]=mv_scores(m,Q);
            m=mv_validate(m,D.Y,Y(J,:),G,L);
            % Hold the fitted boundary and gain fixed. Refit thresholds only.
            S0=first_order(m,Q,b,true);
            off=m;off.opt.gains=0;
            off=mv_validate(off,D.Y,Y(J,:),S0,zeros(size(S0)));
            [G,L,b]=mv_scores(m,U);
            S=G+m.gain*L;R=first_order(m,U,b,false);
            v=mlpc_metrics(Y(T,:),S,mlpc_decide(S,m.rule));
            w=mlpc_metrics(Y(T,:),R,mlpc_decide(R,off.rule));
            sizes=cellfun(@numel,m.F);nonzero=cellfun(@nnz,m.F);
            groups=sum(cellfun(@(x)size(x,1),m.F));
            active=sum(cellfun(@(x)nnz(any(x~=0,2)),m.F));
            row=[a.lambda1 a.lambda2 h.objective(1) h.objective(end) h.iterations ...
                sizes(1) nonzero(1) sizes(end) nonzero(end) ...
                sum(sizes(2:end-1)) sum(nonzero(2:end-1)) groups active m.gain ...
                v.acc v.auc v.macro v.micro w.acc w.auc w.macro w.micro];
            fprintf(fid,'%s,%d,%s',name,k,a.penalty);
            fprintf(fid,',%.17g',row);fprintf(fid,'\n');
        end
        fprintf('PASS %s TT %d, matched starting objective and additive paths.\n',name,k);
        clear D Q U m off
    end
end
end

function S=first_order(m,Z,b,check)
% Carry constant and degree-one terms separately through the TT chain.
% Degree refers to mapped views conditional on the predicted sample code.
n=size(b,1);u=m.F{end}(end,:)+m.gain*b;v=zeros(size(u));r=m.shape.r;
for j=numel(Z):-1:1
    C=m.F{j+1};
    assert(all(Z{j}(:,end)==1));
    constant=reshape(C(end,:),r(j),r(j+1));
    T=reshape(Z{j}(:,1:end-1)*C(1:end-1,:),n,r(j),r(j+1));
    v=v*constant'+mv_right(T,u,1);
    u=u*constant';
end
S=(u+v)*m.F{1}';
if check
    % Independent reference on validation rows via one active view at a time.
    id=1:min(13,n);B=m.F{end}(end,:)+m.gain*b(id,:);
    W=cellfun(@(x)[zeros(numel(id),size(x,2)-1),ones(numel(id),1)],Z,'UniformOutput',false);
    R=(1-numel(Z))*mv_forward(W,m.F,m.shape,B);
    for j=1:numel(Z)
        A=W;A{j}=Z{j}(id,:);R=R+mv_forward(A,m.F,m.shape,B);
    end
    assert(norm(S(id,:)-R,'fro')<1e-9);
end
end
