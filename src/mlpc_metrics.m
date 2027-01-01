function out=mlpc_metrics(Y,S,H)
%MLPC_METRICS Binary example Jaccard, tie-correct AUC and F1.
% Undefined example Jaccard or example AUC contributes zero. Constant
% labels are omitted from label AUC. Macro F1 averages over ALL labels.
if nargin<3, H=S>=0.5; end
Y=full(double(Y)); S=full(double(S)); H=full(double(H));
if isempty(Y)||~isequal(size(Y),size(S),size(H))||any(~isfinite(S(:)))||...
   any(Y(:)~=0 & Y(:)~=1)||any(H(:)~=0 & H(:)~=1)
    error('MLPC:metrics','Require paired binary targets/decisions and finite scores.');
end
tp=Y.*H; count=Y+H;
acc=mean(sum(tp,2)./max(1,sum(count-tp,2)));
macro=mean(2*sum(tp,1)./max(1,sum(count,1)));
micro=2*sum(tp(:))/max(1,sum(count(:)));
[a,v]=row_auc(Y,S); [b,u]=row_auc(Y',S');
out=struct('acc',acc,'auc',mean(a),'macro',macro,'micro',micro,...
    'auc_example_valid',mean(a(v)),'auc_label',mean(b(u)),...
    'valid_labels',sum(u),'valid_examples',sum(v),'exact',mean(all(Y==H,2)));
end

function [auc,valid]=row_auc(Y,S)
[n,l]=size(S); [V,I]=sort(S,2,'ascend');
J=bsxfun(@plus,(1:n)',(I-1)*n);
rank=repmat(1:l,n,1);
if any(any(diff(V,1,2)==0))
    % Average the ranks within each tie run, including ties at either end.
    starts=[true(n,1) diff(V,1,2)~=0]'; group=cumsum(starts(:));
    R=rank'; avg=accumarray(group,R(:))./accumarray(group,1);
    rank=reshape(avg(group),l,n)';
end
p=sum(Y,2); den=p.*(l-p); valid=den>0;
auc=(sum(Y(J).*rank,2)-p.*(p+1)/2)./max(1,den);
end
