function bench_sparse5(file,names,splits,options)
%BENCH_SPARSE5 Full TT individual-code thinning on 60/20/20 holdouts.
% bench_sparse5('sparse5.csv')                                     % V4
% bench_sparse5('sparse5_press.csv',[],[],@press_options)         % V5
% The mask and objective use only the training design, factors and labels.
% Timings are single CPU measurements excluding loading and assessment.
if nargin<1,file='sparse5.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
if nargin<4,options=@response_options;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,gain,n_train,rank,b_size,b_nnz,b_sparse_nnz,full_size,'...
    'full_nnz,full_sparse_nnz,active_before,active_after,objective,new_objective,'...
    'loss,new_loss,trials,step,moment_error,map_error,val_max_diff,val_flips,'...
    'test_max_diff,test_flips,acc,auc,macro_f1,micro_f1,fit_cpu_s,sparse_cpu_s\n']);
for d=1:numel(names)
    name=names{d};
    for k=splits
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
        A=ix(I);Q=ix(J);R=Y(I,:);V=Y(J,:);o=options(name,k,'TT');
        t=cputime;shift=[];
        if o.pressCodes
            [D,W]=mv_design(A,R,Q,o);shift=D.warm.pressShift;
            [m,h]=mv_train(D,o);[gv,lv]=mv_scores(m,W);
            m=mv_validate(m,R,V,gv,lv);
            clear D W
        else
            [m,h]=mvmlpc_train(A,R,Q,V,o);
        end
        fit=cputime-t;
        t=cputime;[s,b]=mvmlpc_sparse_codes(m,R,shift);elapsed=cputime-t;
        assert(abs(h.objective(end)-b.objective)<1e-9*max(1,b.objective));
        assert(b.newObjective<=b.objective&&b.after<=b.before);
        B=m.F{end}(1:end-1,:);Z=s.F{end}(1:end-1,:);
        assert(isequal(any(B,2),any(Z,2))&&~any(Z(B==0)));
        assert(m.parameters==s.parameters&&m.nonzeros-s.nonzeros==b.before-b.after);
        [a,u]=mvmlpc_apply(m,Q);[c,v]=mvmlpc_apply(s,Q);
        val=[max(abs(a(:)-c(:))) nnz(u~=v)];
        % Test is used only to check the final predictor.
        U=ix(T);[a,u]=mvmlpc_apply(m,U);[c,v]=mvmlpc_apply(s,U);
        test=[max(abs(a(:)-c(:))) nnz(u~=v)];
        assert(all([val test]==0));
        metric=mlpc_metrics(Y(T,:),c,v);
        row=[k m.gain numel(I) size(B,2) b.size b.before b.after m.parameters ...
            m.nonzeros s.nonzeros nnz(any(B,2)) nnz(any(Z,2)) b.objective ...
            b.newObjective b.loss b.newLoss b.trials b.step b.momentError ...
            b.mapError val test metric.acc metric.auc metric.macro metric.micro fit elapsed];
        fprintf(fid,'%s',name);fprintf(fid,',%.17g',row);fprintf(fid,'\n');
        fprintf('%s %d, B nnz %d -> %d, objective %.4f -> %.4f, %.2fs\n',...
            name,k,b.before,b.after,b.objective,b.newObjective,elapsed);
        clear m s A X ix U Q
    end
end
end
