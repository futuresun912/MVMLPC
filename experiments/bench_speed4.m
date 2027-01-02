function bench_speed4(file,names,splits)
%BENCH_SPEED4 V3 TT with only fastDesign toggled, 60% training.
% One CPU-time pair per split. Exclude data loading, compilation, test
% prediction and packing. Alternate fit order. No test labels are read.
if nargin<1,file='speed4.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
f=fopen(file,'w');assert(f>0);guard=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['dataset,split,sym_mex,rbf_mex,fast_first,design_cpu,fast_design_cpu,'...
    'design_ratio,fit_cpu,fast_fit_cpu,fit_ratio,ridge,rank,gain,fast_gain,'...
    'max_gcv_diff,max_train_design_diff,max_val_design_diff,max_score_diff,flips\n']);
native=exist('mv_sym_mex','file')==3;
rbf=exist('mv_rbf_mex','file')==3;
for d=1:numel(names)
    name=names{d};
    for s=splits
        [X,Y,I,J,T]=mv_data(name,s,true);
        ix=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
        A=ix(I);Q=ix(J);U=ix(T);V=Y(J,:);Y=Y(I,:);
        o=adaptive_options(name,s,'TT');
        fastFirst=mod(s,2);order=[1 2];if fastFirst,order=fliplr(order);end
        train=cell(1,2);val=cell(1,2);P=cell(1,2);H=cell(1,2);
        dt=zeros(1,2);fit=dt;ridge=dt;gain=dt;
        for k=order
            o.fastDesign=k==2;
            t=cputime;
            [D,Z]=mv_design(A,Y,Q,o);
            dt(k)=cputime-t;
            m=mv_train(D,o);
            [G,L]=mv_scores(m,Z);
            m=mv_validate(m,Y,V,G,L);
            fit(k)=cputime-t;
            train{k}=D.X;val{k}=Z;
            ridge(k)=D.warm.ridge;gcv(k,:)=D.warm.gcv; %#ok<AGROW>
            gain(k)=m.gain;
            [P{k},H{k}]=mvmlpc_apply(m,U);
            clear m Z
        end
        dc=max(abs(gcv(1,:)-gcv(2,:)));
        dx=difference(train{1},train{2});dz=difference(val{1},val{2});
        err=max(abs(P{1}(:)-P{2}(:)));flips=nnz(H{1}~=H{2});
        assert(ridge(1)==ridge(2)&&dc<1e-9&&max(dx,dz)<1e-8&&err<1e-8&&flips==0);
        row=[s native rbf fastFirst dt dt(1)/dt(2) fit fit(1)/fit(2) ridge(1) ...
            size(D.warm.U,2) gain dc dx dz err flips];
        fprintf(f,'%s',name);fprintf(f,',%.17g',row);fprintf(f,'\n');
        fprintf('%s %d, design %.3fx, fit %.3fx, max diff %.3g\n',name,s,dt(1)/dt(2),fit(1)/fit(2),err);
        clear D X A U Q train val
    end
end
end

function e=difference(X,Q)
e=0;
for i=1:numel(X)
    e=max(e,max(abs(X{i}(:)-Q{i}(:))));
end
end
