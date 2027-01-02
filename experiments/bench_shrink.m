function bench_shrink(file,names,splits)
%BENCH_SHRINK Paired V5 and V6 TT fits, two opposite execution orders.
% Timed region starts with raw training/validation views and ends with
% calibrated, packed, frozen models. No IO, image PCA, MEX compilation,
% sparsification or test-set computation enters the CPU measurements.
if nargin<1,file='shrink_cpu.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
kernels={'mv_chain_mex','mv_lift_mex','mv_rbf_mex','mv_sym_mex','mv_sweep',...
    'mlpc_prox_v8_mex','mlpc_counts_v11_mex','mv_tile_mex'};
assert(all(cellfun(@(x)exist(x,'file')==3,kernels)),'Build all optional kernels first.');
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,v6_first,v5_s1,v6_s1,v5_s2,v6_s2,speedup,'...
    'gain5,gain6,score_diff,common_rule_changes,v6_bytes,v5_bytes,acc,auc,macro_f1,micro_f1\n']);
for d=1:numel(names)
    name=names{d};
    for k=splits
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        A=ix(I);B=ix(J);Q=ix(T);R=Y(I,:);V=Y(J,:);clear X ix
        opts={press_options(name,k),shrink_options(name,k)};
        opts{1}.fastFit=true;
        times=zeros(2,2);err=0;flips=0;
        for rep=1:2
            order=[1 2];if mod(k+rep,2),order=[2 1];end
            for j=order
                start=cputime;
                m=mvmlpc_train(A,R,B,V,opts{j});
                p{j}=mvmlpc_compile(mvmlpc_pack(m),true); %#ok<AGROW>
                times(rep,j)=cputime-start;
                clear m
            end
            [s,h]=mvmlpc_infer(p{1},Q);[a,b]=mvmlpc_infer(p{2},Q);
            err=max(err,max(abs(a(:)-s(:))));
            flips=max(flips,nnz(h~=mlpc_decide(a,p{1}.rule)));
            assert(err<1e-9 && flips==0);
            if rep==1,reference=b;else,assert(isequal(reference,b));end
        end
        v=mlpc_metrics(Y(T,:),a,b);
        v5=p{1};v6=p{2};u=whos('v5');w=whos('v6');
        ratio=sum(times(:,1))/sum(times(:,2));
        fprintf(fid,'%s,%d,%d',name,k,mod(k+1,2));
        fprintf(fid,',%.17g',[reshape(times',1,[]) ratio v5.gain v6.gain ...
            err flips w.bytes u.bytes v.acc v.auc v.macro v.micro]);fprintf(fid,'\n');
        fprintf('PASS %s %d both orders, CPU ratio %.3fx, drift %.3g\n',name,k,ratio,err);
        clear A B Q p v5 v6
    end
end
end
