function b=mv_codes(m,Z,ids,w)
% Predict B in its tensor boundary space. Never index test labels.
if strcmp(m.opt.part,'global')
    b=zeros(size(Z{1},1),size(m.F{end},2));
elseif isfield(m,'codeMap')
    z=cellfun(@(x)x(:,1:end-1),Z,'UniformOutput',false);
    A=horzcat(z{:});
    if isfield(m.codeMap,'response')
        A=mv_response_features(A,m.codeMap.response);
    end
    b=A*m.codeMap.W+m.codeMap.bias;
else
    if nargin<3,[ids,w]=mv_neighbors(m.X,Z,m.opt.k);end
    b=mv_weber(m.F{end}(1:end-1,:),m.gram,ids,w);
end
end
