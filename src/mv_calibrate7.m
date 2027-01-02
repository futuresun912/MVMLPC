function rule=mv_calibrate7(rule,S,V)
%MV_CALIBRATE7 Shrink a soft F-beta cut toward each pooled threshold.
% S contains unnormalized validation scores after choosing the gain.
% Use the pooled rule before label shrinkage. Preserve fallback decisions.
% Only complete groups of tied scores define distinct attainable cuts.
[n,d]=size(S);
if isempty(S)||~ismatrix(S)||~isreal(S)||~isequal(size(S),size(V))||...
        any(~isfinite(S(:)))||~isreal(V)||any(V(:)~=0 & V(:)~=1)
    error('MV:softCalibration','Expected finite validation scores and aligned binary labels.');
end
for name={'scale','offset','threshold'}
    x=rule.(name{1});
    if ~isreal(x)||~isequal(size(x),[1 d])||any(~isfinite(x))
        error('MV:softRule','Expected finite row vectors in the pooled calibration rule.');
    end
end
if any(rule.scale<=0)
    error('MV:softRule','The calibration scale must be positive.');
end
V=full(double(V));
S=full(double(S));
p=sum(V,1);
use=find(p>0 & p<n & max(S,[],1)>min(S,[],1));
if isempty(use),return;end
[z,idx]=sort(S(:,use),1,'descend');
idx=idx+n*(use-1);
tp=cumsum(V(idx),1);
% beta^2 = 0.8 gives precision slightly more weight than recall.
f=1.8*tp./((1:n)'+.8*p(use));
f([z(1:end-1,:)==z(2:end,:);false(1,numel(use))])=-Inf;
% Reduce the contribution of suboptimal cuts as positive counts grow.
a=exp((f-max(f,[],1)).*(16*sqrt(p(use))));
cut=sum(a.*z,1)./sum(a,1);
target=(cut-rule.offset(use))./rule.scale(use);
base=rule.threshold(use);
t=base+(.6*n/(n+256))*(target-base);
valid=isfinite(t);
rule.threshold(use(valid))=t(valid);
end
