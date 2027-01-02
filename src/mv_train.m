function [m,h]=mv_train(D,o)
% Fit cores and a single transfer rule for an existing design.
[m,h]=mv_fit_cores(D,o);
F=m.F;
if isfield(o,'transfer')&&strcmp(o.transfer,'ridge')&&~strcmp(o.part,'global')
    if isfield(o,'responseCodes') && o.responseCodes
        views=cellfun(@(x)x(:,1:end-1),D.X,'UniformOutput',false);
        if isfield(o,'pressCodes') && o.pressCodes
            if ~isfield(D.warm,'pressShift')
                error('MV:pressDesign','Rebuild the training design with pressCodes=true.');
            end
            [Z,t]=mv_response_features(horzcat(views{:}),D.warm,true,D.warm.pressShift);
        else
            [Z,t]=mv_response_features(horzcat(views{:}),D.warm,true);
        end
        m.codeMap=mv_code_fit({[Z,ones(size(Z,1),1)]},F{end}(1:end-1,:),o.codeRidge);
        m.codeMap.response=t;
    else
        m.codeMap=mv_code_fit(D.X,F{end}(1:end-1,:),o.codeRidge);
    end
else
    m.gram=mv_gram(F,m.shape);
end
% Optional training-only support reduction. Keep the solver trace intact.
if isfield(o,'sparseCodes') && o.sparseCodes
    shift=[];
    if o.pressCodes,shift=D.warm.pressShift;end
    [m,h.sparsification]=mvmlpc_sparse_codes(m,D.Y,shift);
end
end
