function report=verify_calibration(out,names,splits)
%VERIFY_CALIBRATION Replay transfer_split decisions without refitting.
% setup_mvmlpc; verify_calibration('runs')
% verify_calibration('runs',{'emotions'},1) checks just one holdout.
% Test labels are never used. Test and refit arrays contain combined scores,
% so their decisions can be checked but their components cannot be recovered.
if nargin<1,out='runs';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,splits=1:5;end
root=fileparts(fileparts(mfilename('fullpath')));
arms={'TT','TR','CP','global','noLocal'};
report=struct('files',0,'rules',0,'validationEntries',0,'testEntries',0,'refitEntries',0);
assert(iscell(names)&&~isempty(names)&&numel(unique(names))==numel(names));
validateattributes(splits,{'numeric'},{'vector','nonempty','integer','>=',1,'<=',5});
assert(numel(unique(splits))==numel(splits));
for j=1:numel(names)
    name=names{j};
    for k=reshape(splits,1,[])
        opt=transfer_options(name,k);
        assert(opt.balance&&isequal(opt.gains,[0 .25 .5 1 2]));
        key=sprintf('%s_%d',name,k);
        file=name;
        if ismember(name,{'mirflickr','pascal07'}),file=key;end
        data=load(fullfile(root,'data',[file '.mat']),'Y','perm');
        d=load(fullfile(out,[key '.mat']));
        assert(strcmp(d.name,name)&&d.split==k);
        n=size(data.Y,1);
        ids=load(fullfile(root,'reference',sprintf('split_%d.csv',n)));
        ids=ids(:,k);
        assert(isequal(sort(ids),(1:n)')&&isequal([d.I;d.J;d.T],ids));
        assert(numel(d.I)==round(.6*n)&&numel(d.T)==n-round(.8*n));
        if ~strcmp(file,name),assert(isequal(data.perm(:),ids));end
        Y=full(double(data.Y(d.I,:)));V=full(double(data.Y(d.J,:)));
        clear data
        assert(all(Y(:)==0|Y(:)==1)&&all(V(:)==0|V(:)==1));
        for i=1:numel(arms)
            arm=arms{i};r=d.rows.(arm);gains=opt.gains;
            if strcmp(arm,'global')
                gains=1;assert(~any(r.lv(:)));
            elseif strcmp(arm,'noLocal')
                gains=0;
                assert(isequal(r.gv,d.rows.TT.gv)&&isequal(r.lv,d.rows.TT.lv));
            end
            assert(isequal(size(V),size(r.gv),size(r.lv))&&all(isfinite([r.gv(:);r.lv(:)])));
            [gain,rule]=select_rule(Y,V,r.gv,r.lv,gains);
            assert(gain==r.gain&&isequal(rule,r.rule),'Calibration mismatch for %s %s.',key,arm);
            val=r.gv+gain*r.lv;
            assert(isequal(val,r.val)&&isequal(decide(val,rule),mlpc_decide(r.val,r.rule)));
            assert(isequal(size(r.test),size(r.refit),[numel(d.T),size(V,2)]));
            assert(all(isfinite(r.test(:)))&&all(isfinite(r.refit(:))));
            assert(isequal(decide(r.test,rule),r.H)&&isequal(decide(r.refit,rule),r.H80));
            if strcmp(arm,'TT')&&gain==0
                assert(isequal(r.test,d.rows.noLocal.test)&&isequal(r.refit,d.rows.noLocal.refit));
            end
            report.rules=report.rules+1;
            report.validationEntries=report.validationEntries+numel(r.val);
            report.testEntries=report.testEntries+numel(r.H);
            report.refitEntries=report.refitEntries+numel(r.H80);
        end
        report.files=report.files+1;
        fprintf('PASS %s, five validation calibrations and both test decision matrices per arm\n',key);
    end
end
fprintf('Verified %d files and %d rules. Entries for validation/test/refit %d/%d/%d.\n',...
    report.files,report.rules,report.validationEntries,report.testEntries,report.refitEntries);
end

function [gain,r]=select_rule(Y,V,G,L,gains)
% Independent enumeration without calling mv_validate, mlpc_calibrate or mv_balance.
freq=mean(Y,1);prior=(freq+.01)/mean(freq+.01);force=all(any(Y,2));
grid=[.05 .075 .10 .125 .15 .175 .20 .225 .25 .275 .30 .325 .35 .375 .40 .425 .45 .475 .50 .55 .60 .65];
best=-Inf;
for g=gains
    S=G+g*L;score=-Inf;
    for alpha=[0 .2 .4]
        thresholds=(prior.^alpha)'*grid;
        [v,j]=max(utility(S,V,thresholds,force,1));
        if v>score
            score=v;
            candidate=struct('threshold',thresholds(:,j)','atleastone',force,'base',grid(j),'alpha',alpha);
        end
    end
    m=mlpc_metrics(V,S,decide(S,candidate));
    value=(m.acc+m.macro+m.micro+m.auc)/4-.25*mean((S(:)-V(:)).^2);
    if value>best,best=value;gain=g;r=candidate;end
end
S=G+gain*L;
r.offset=zeros(size(freq));r.scale=ones(size(freq));
best=utility(S,V,r.threshold',force,3);
grid=[.01 .02 .035 .05:.025:.50 .55 .60 .65 .75 1 2];
thresholds=repmat(grid,numel(freq),1);
for rho=[0 .3 .6 .85]
    for alpha=[0 .2 .4 .6]
        offset=rho*freq;scale=prior.^alpha;
        [v,j]=max(utility((S-offset)./scale,V,thresholds,force,3));
        if v>best+1e-12
            best=v;
            r=struct('threshold',thresholds(:,j)','atleastone',force,'base',grid(j),...
                'alpha',alpha,'offset',offset,'scale',scale);
        end
    end
end
end

function value=utility(S,V,thresholds,force,weight)
% Reuse the optional low-level count primitive. The fallback evaluates
% every threshold explicitly to cross-check compiled calibration results.
if exist('mlpc_counts_v11_mex','file')==3
    [N,T,P,U]=mlpc_counts_v11_mex(S,V,thresholds,force);
    acc=mean(T./max(1,sum(V,2)+N-T),1);
    macro=mean(2*U./max(1,sum(V,1)'+P),1);
    micro=2*sum(U,1)./max(1,sum(V(:))+sum(P,1));
    value=acc+weight*macro+micro;
else
    value=zeros(1,size(thresholds,2));
    for i=1:numel(value)
        H=decide(S,struct('threshold',thresholds(:,i)','atleastone',force));
        hit=H&V;
        acc=mean(sum(hit,2)./max(1,sum(H|V,2)));
        macro=mean(2*sum(hit,1)./max(1,sum(H+V,1)));
        micro=2*nnz(hit)/max(1,nnz(H)+nnz(V));
        value(i)=acc+weight*macro+micro;
    end
end
end

function H=decide(S,r)
if isfield(r,'scale'),S=(S-r.offset)./r.scale;end
H=S>=r.threshold;
if r.atleastone
    none=find(sum(H,2)==0);
    [~,idx]=max(S(none,:),[],2);
    H(none+(idx-1)*size(S,1))=true;
end
end
