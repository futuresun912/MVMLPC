function H=mlpc_decide(S,rule)
%MLPC_DECIDE Apply a validation-fitted multilabel decision rule.
if isfield(rule,'scale'),S=(S-rule.offset)./rule.scale;end
H=bsxfun(@ge,S,rule.threshold);
if rule.atleastone
    ids=find(~any(H,2));
    [~,j]=max(S(ids,:),[],2);
    H(sub2ind(size(H),ids(:),j(:)))=true;
end
if isfield(rule,'tail'),H=H | bsxfun(@ge,S,rule.tail);end
end
