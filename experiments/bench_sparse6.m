function bench_sparse6(file,names,splits)
%BENCH_SPARSE6 Measure optional V5 PRESS code refinement for TR and CP.
% Use one shared design per 60/20/20 split. Report its cost separately.
% Fit includes validation. Refinement times exclude independent checks.
if nargin<1,file='sparse6.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,format,gain,n_train,width,b_size,b_nnz,b_sparse_nnz,full_size,'...
    'full_nnz,full_sparse_nnz,active_before,active_after,objective,new_objective,'...
    'loss,new_loss,trials,step,moment_error,map_error,val_max_diff,val_flips,'...
    'test_max_diff,test_flips,acc,auc,macro_f1,micro_f1,design_cpu_s,fit_cpu_s,sparse_cpu_s\n']);
for d=1:numel(names)
    name=names{d};
    for k=splits
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
        A=ix(I);Q=ix(J);R=Y(I,:);V=Y(J,:);U=ix(T);
        clear ix X
        o=press_options(name,k);o.fastFit=true;
        t=cputime;[D,W]=mv_design(A,R,Q,o);design=cputime-t;
        clear A
        for fmt={'TR','CP'}
            o.format=fmt{1};
            t=cputime;
            [m,h]=mv_train(D,o);[gv,lv]=mv_scores(m,W);
            m=mv_validate(m,R,V,gv,lv);
            fit=cputime-t;
            t=cputime;
            [s,b]=mvmlpc_sparse_codes(m,R,D.warm.pressShift);
            elapsed=cputime-t;
            assert(abs(h.objective(end)-b.objective)<1e-9*max(1,b.objective));
            assert(b.newObjective<=b.objective&&b.after<=b.before);
            B=m.F{end}(1:end-1,:);Z=s.F{end}(1:end-1,:);
            assert(isequal(any(B,2),any(Z,2))&&~any(Z(B==0)));
            assert(m.parameters==s.parameters&&m.nonzeros-s.nonzeros==b.before-b.after);
            assert(isequal(m.F(1:end-1),s.F(1:end-1)));
            assert(isequal(m.F{end}(end,:),s.F{end}(end,:)));
            % Verify all factors, including the shared row, outside the timer.
            E=mv_forward(s.X,s.F,s.shape,Z+s.F{end}(end,:))-R;
            weights=[o.lambda2,repmat(o.lambda1,1,numel(s.X)),o.lambda2];
            loss=sum(E(:).^2);
            obj=loss+sum(weights.*cellfun(@(f)mlpc_penalty(f,o),s.F));
            assert(abs(loss-b.newLoss)<=1e-10*max(1,loss));
            assert(abs(obj-b.newObjective)<=1e-10*max(1,obj));
            [a,u]=mvmlpc_apply(m,Q);[c,v]=mvmlpc_apply(s,Q);
            val=[max(abs(a(:)-c(:))) nnz(u~=v)];
            [a,u]=mvmlpc_apply(m,U);[c,v]=mvmlpc_apply(s,U);
            test=[max(abs(a(:)-c(:))) nnz(u~=v)];
            assert(all([val test]==0));
            metric=mlpc_metrics(Y(T,:),c,v);
            row=[m.gain numel(I) size(B,2) b.size b.before b.after m.parameters ...
                m.nonzeros s.nonzeros nnz(any(B,2)) nnz(any(Z,2)) b.objective ...
                b.newObjective b.loss b.newLoss b.trials b.step b.momentError ...
                b.mapError val test metric.acc metric.auc metric.macro metric.micro ...
                design fit elapsed];
            fprintf(fid,'%s,%d,%s',name,k,o.format);fprintf(fid,',%.17g',row);fprintf(fid,'\n');
            fprintf('%s %d %s, B nnz %d -> %d, objective %.4f -> %.4f, %.2fs\n',...
                name,k,o.format,b.before,b.after,b.objective,b.newObjective,elapsed);
            clear m s
        end
        clear D W U Q
    end
end
end
