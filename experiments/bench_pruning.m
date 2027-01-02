function bench_pruning(file,names,splits,options)
%BENCH_PRUNING Paired TT packed ridge models on fixed 60/20/20 splits.
% Default to V2. To measure pruning separately after adaptive calibration:
% bench_pruning('results/pruning_adaptive.csv',[],[],@adaptive_options)
% CPU times are medians over six alternating, warmed calls to mvmlpc_apply,
% including feature transforms and binary decisions, excluding model fit.
if nargin<1,file='pruning_v3.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
if nargin<4,options=@transfer_options;end
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,gain,n_validation,n_test,fraction,trials,parameters,'...
    'nnz,pruned_nnz,density,pruned_density,val_max_drift,val_mse_delta,'...
    'val_auc,val_pruned_auc,val_auc_label,val_pruned_auc_label,'...
    'test_max_drift,test_mse_delta,test_flips,'...
    'acc,pruned_acc,auc,pruned_auc,macro_f1,pruned_macro_f1,'...
    'micro_f1,pruned_micro_f1,auc_label,pruned_auc_label,'...
    'prune_cpu,base_cpu,pruned_cpu,speedup\n']);
for k=1:numel(names)
    name=names{k};
    for split=splits
        [X,Y,I,J,T]=mv_data(name,split,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        o=options(name,split,'TT');
        Q=ix(J);V=Y(J,:);
        p=mvmlpc_pack(mvmlpc_train(ix(I),Y(I,:),Q,V,o));
        t=cputime;
        [z,r]=mvmlpc_prune(p,Q,V);
        elapsed=cputime-t;
        [A,H]=mvmlpc_apply(p,Q);[B,G]=mvmlpc_apply(z,Q);
        assert(isequal(G,H)&&max(abs(A(:)-B(:)))<=1e-3);
        % Only now access test rows. No test-based choice between p and z.
        U=ix(T);W=Y(T,:);
        [A,H]=mvmlpc_apply(p,U);[B,G]=mvmlpc_apply(z,U);
        base=mlpc_metrics(W,A,H);v=mlpc_metrics(W,B,G);
        times=zeros(6,2);models={p,z};
        for j=1:size(times,1)
            order=[1 2];if mod(j,2),order=[2 1];end
            for i=order
                m=models{i};t=cputime;
                [~,~]=mvmlpc_apply(m,U);
                times(j,i)=cputime-t;
            end
        end
        cpu=median(times,1);
        row=[split,p.gain,numel(J),numel(T),r.fraction,r.trials,r.parameters,...
            r.before,r.after,r.before/r.parameters,r.after/r.parameters,...
            r.maxDrift,r.mseDelta,r.base.auc,r.validation.auc,...
            r.base.auc_label,r.validation.auc_label,max(abs(A(:)-B(:))),...
            mean((W(:)-B(:)).^2)-mean((W(:)-A(:)).^2),nnz(H~=G),...
            base.acc,v.acc,base.auc,v.auc,base.macro,v.macro,base.micro,v.micro,...
            base.auc_label,v.auc_label,elapsed,cpu,cpu(1)/cpu(2)];
        fprintf(fid,'%s',name);fprintf(fid,',%.15g',row);fprintf(fid,'\n');
        fprintf('%s %d, nnz %d -> %d, test flips %d\n',name,split,r.before,r.after,nnz(H~=G));
    end
end
end
