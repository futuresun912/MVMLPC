function check_external(file,shrink)
%CHECK_EXTERNAL Supplementary tasks only. Neither version matches Table 6.
% Each observation is held out for testing once. Keep all recordings by
% each speaker together, including the validation partition.
if nargin<1,file='press_external.csv';end
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<2,shrink=false;end
validateattributes(shrink,{'logical'},{'scalar'});
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,fold,n_train,n_validation,n_test,format,model,' ...
    'gain,acc,auc,macro_f1,micro_f1\n']);
models={'press','response','off'};
for task={'emodb535','yahoo8'}
    name=task{1};
    data=load(fullfile(root,'data',[name '.mat']));
    Y=full(double(data.Y));n=size(Y,1);
    X=reshape(data.X,1,[]);clear ids
    if strcmp(name,'emodb535')
        assert(isequal(size(Y),[535 7])&&all(sum(Y,2)==1));
        [who,~,idx]=unique(data.speakers(:));
        assert(numel(who)==10);
        group=ceil(idx/2);
    else
        assert(isequal(size(Y),[8157 8])&&isequal(cellfun(@(x)size(x,2),X),[5039 5297]));
        rng(912303,'twister');
        group=zeros(n,1);group(randperm(n))=ceil((1:n)'*5/n);
    end
    for k=1:5
        ids=mod(group-k,5);
        I=find(ids>=2);J=find(ids==1);T=find(ids==0);
        if isfield(data,'speakers')
            assert(isempty(intersect(data.speakers(T),data.speakers([I;J]))));
            assert(isempty(intersect(data.speakers(I),data.speakers(J))));
        end
        views=X;
        if strcmp(name,'yahoo8')
            % A train-only vocabulary limits the eigensystem to 1024 columns.
            % Exclude labels from vocabulary selection and feature projection.
            for v=1:2
                [~,order]=sort(full(sum(X{v}(I,:)~=0,1)),'descend');
                views{v}=sparse(double(X{v}(:,order(1:512))));
            end
        end
        take=@(i)cellfun(@(x)x(i,:),views,'UniformOutput',false);
        o=mv_options(struct('transfer','ridge','balance',true,'gains',[0 16],...
            'adaptive',true,'tailCoverage',.5,'maxIter',4,'seed',41100+k,...
            'ridge',2.^(-4:4),'responseCodes',true,'pressCodes',true,...
            'fastFit',true,'fastDesign',true));
        o.labelShrink=shrink;
        [D,Q]=mv_design(take(I),Y(I,:),take(J),o);
        U=mv_transform(take(T),D.maps);
        A=cellfun(@(x)x(:,1:end-1),D.X,'UniformOutput',false);
        [F,t]=mv_response_features(horzcat(A{:}),D.warm,true);
        for fmt={'TT','TR','CP'}
            o.format=fmt{1};m=mv_train(D,o);
            old=m;old.codeMap=mv_code_fit({[F,ones(numel(I),1)]},m.F{end}(1:end-1,:),o.codeRidge);
            old.codeMap.response=t;
            [G,L]=mv_scores(m,Q);[~,R]=mv_scores(old,Q);
            fits={mv_validate(m,D.Y,Y(J,:),G,L),mv_validate(old,D.Y,Y(J,:),G,R),...
                  mv_validate(m,D.Y,Y(J,:),G,zeros(size(G)))};
            for j=1:3
                z=fits{j};[g,l]=mv_scores(z,U);S=g+z.gain*l;
                val=mlpc_metrics(Y(T,:),S,mlpc_decide(S,z.rule));
                fprintf(fid,'%s,%d,%d,%d,%d,%s,%s',name,k,numel(I),numel(J),numel(T),...
                    fmt{1},models{j});
                fprintf(fid,',%.17g',[z.gain,val.acc,val.auc,val.macro,val.micro]);
                fprintf(fid,'\n');
            end
        end
        fprintf('PASS %s holdout %d\n',name,k);
    end
end
end
