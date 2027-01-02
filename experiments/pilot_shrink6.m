function pilot_shrink6(file,raw,names)
%PILOT_SHRINK6 Compare threshold weights within validation rows only.
% First call run_press('press_runs') to produce the V5 score components.
% No test scores or labels enter this comparison.
if nargin<1,file='shrink6_validation.csv';end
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
                a.opt=d.o;a.opt.labelShrink=true;
                m=mv_adaptive(a,Y,V(fit,:),r.gv(fit,:),r.press.lv(fit,:));
                S=r.gv+m.gain*r.press.lv;
                a.opt.labelShrink=false;
                base=mv_adaptive(a,Y,V(fit,:),r.gv(fit,:),r.press.lv(fit,:));
                assert(m.gain==base.gain);
                [weights,tags]=cuts(base.rule,V(fit,:),S(fit,:));
                H=mlpc_decide(S(held,:),m.rule);
                reference=mlpc_metrics(V(held,:),S(held,:),H);
                for j=1:numel(tags)
                    rule=base.rule;rule.threshold=weights(j,:);
                    h=mlpc_decide(S(held,:),rule);
                    if strcmp(tags{j},'n256'),assert(isequal(H,h));end
                    % Scores are unchanged, so compute example AUC just once.
                    hit=h.*V(held,:);den=h+V(held,:);
                    acc=mean(sum(hit,2)./max(1,sum(den-hit,2)));
                    macro=mean(2*sum(hit,1)./max(1,sum(den,1)));
                    micro=2*sum(hit(:))/max(1,sum(den(:)));
                    fprintf(fid,'%s,%d,%s,%d,%d,%d,%s',name,k,fmt{1},half,...
                        numel(fit),numel(held),tags{j});
                    fprintf(fid,',%.17g',[m.gain acc reference.auc macro micro]);
                    fprintf(fid,'\n');
                end
            end
        end
        fprintf('PASS validation only %s %d\n',name,k);
    end
end
end

function [threshold,tags]=cuts(rule,V,S)
[n,d]=size(S);p=sum(V,1);cut=rule.threshold;
[z,id]=sort(S,1,'descend');offsets=(0:d-1)*n;
f1=2*cumsum(V(id+offsets),1)./((1:n)'+p);
f1([z(1:end-1,:)==z(2:end,:);false(1,d)])=-Inf;
[~,ix]=max(f1,[],1);
best=(z(ix+offsets)-rule.offset)./rule.scale;
skip=p==0 | p==n | z(1,:)==z(end,:) | ~isfinite(best);
best(skip)=cut(skip);
tags={'pooled','quarter','half','three_quarters','n128','n256','p12','p24','cap512'};
w={0,.25,.5,.75,.5*n/(n+128),.5*n/(n+256),.5*p./(p+12),.5*p./(p+24),...
    .5*min(1,n/512)};
threshold=zeros(numel(w),d);
for j=1:numel(w)
    threshold(j,:)=cut+w{j}.*(best-cut);
end
end
