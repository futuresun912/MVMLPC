function pilot_calibrate7(file,raw,names)
%PILOT_CALIBRATE7 Paired ablations inside the original validation rows.
% Use the same odd/even halves as pilot_shrink6. Fit each gain, pooled cut
% and label rule without access to the other half. Only V5 training and
% validation indices, validation score components and labels are used.
if nargin<1,file='calibration7.csv';end
if nargin<2,raw='press_runs';end
if nargin<3,names={'emotions','plant','scene','pascal07','mirflickr'};end
root=fileparts(fileparts(mfilename('fullpath')));
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,format,held_half,n_calibration,n_evaluation,' ...
    'weight_rule,gain,acc,auc,macro_f1,micro_f1\n']);
for i=1:numel(names)
    name=names{i};
    for k=1:5
        suffix='';
        if ismember(name,{'mirflickr','pascal07'}),suffix=sprintf('_%d',k);end
        d=load(fullfile(raw,sprintf('%s_%d.mat',name,k)),...
            'name','split','version','rows','I','J','o');
        assert(d.version==5 && d.split==k && strcmp(d.name,name));
        x=load(fullfile(root,'data',[name suffix '.mat']),'Y');
        Y=full(double(x.Y(d.I,:)));V=full(double(x.Y(d.J,:)));clear x
        for fmt={'TT','TR','CP'}
            r=d.rows.(fmt{1});
            for half=1:2
                fit=(3-half):2:size(V,1);held=half:2:size(V,1);
                a.opt=d.o;a.opt.labelShrink=false;a.opt.stableCut=false;
                m=mv_adaptive(a,Y,V(fit,:),r.gv(fit,:),r.press.lv(fit,:));
                S=r.gv+m.gain*r.press.lv;
                [cuts,tags]=variants(m.rule,V(fit,:),S(fit,:));
                rule=mv_calibrate7(m.rule,S(fit,:),V(fit,:));
                assert(max(abs(rule.threshold-cuts(end,:)))<1e-11);
                cuts(end,:)=rule.threshold;
                ref=mlpc_metrics(V(held,:),S(held,:),mlpc_decide(S(held,:),rule));
                scores=S(held,:);truth=V(held,:);
                for j=1:numel(tags)
                    rule=m.rule;rule.threshold=cuts(j,:);
                    h=mlpc_decide(scores,rule);
                    hit=h.*truth;den=h+truth;
                    acc=mean(sum(hit,2)./max(1,sum(den-hit,2)));
                    macro=mean(2*sum(hit,1)./max(1,sum(den,1)));
                    micro=2*sum(hit(:))/max(1,sum(den(:)));
                    fprintf(fid,'%s,%d,%s,%d,%d,%d,%s',name,k,fmt{1},half,...
                        numel(fit),numel(held),tags{j});
                    fprintf(fid,',%.17g',[m.gain acc ref.auc macro micro]);
                    fprintf(fid,'\n');
                end
            end
        end
        fprintf('PASS validation halves %s %d\n',name,k);
    end
end
end

function [cuts,tags]=variants(rule,V,S)
% Hold two V7 settings fixed when varying the third. The hard F1 and
% pooled baselines are checked independently against the V6 archive.
[n,d]=size(S);p=sum(V,1);base=rule.threshold;
[z,id]=sort(S,1,'descend');offsets=(0:d-1)*n;
tp=cumsum(V(id+offsets),1);
skip=p==0 | p==n | z(1,:)==z(end,:);
ties=[z(1:end-1,:)==z(2:end,:);false(1,d)];
tags={'pooled','v6','hard','f1','temp8','temp32','weight5','weightCap','v7'};
beta2=[1 1 .8 1 .8 .8 .8 .8 .8];
temp=[0 0 0 16 8 32 16 16 16];
w5=.5*n/(n+256);w6=.6*n/(n+256);
weights=[0 w5 w6 w6 w6 w6 w5 min(.5,n/(n+512)) w6];
cuts=repmat(base,numel(tags),1);
for j=2:numel(tags)
    b=beta2(j);f=(1+b)*tp./((1:n)'+b*p);
    f(ties)=-Inf;
    [best,ix]=max(f,[],1);
    if temp(j)==0
        t=z(ix+offsets);
    else
        a=exp((f-best).*(temp(j)*sqrt(max(1,p))));
        t=sum((a./sum(a,1)).*z,1);
    end
    target=(t-rule.offset)./rule.scale;
    target(skip)=base(skip);
    cuts(j,:)=base+weights(j)*(target-base);
end
end
