function [m,h]=mv_train(D,o)
% Fit trainable TT, TR or CP cores to an existing design.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(o.seed,'twister');
[F,c]=mv_start(D.X,D.Y,o,D.warm);
[F,h]=mv_optimize(D.X,D.Y,F,c,o);
m=struct('X',{D.X},'maps',{D.maps},'F',{F},'shape',c,'opt',o,'gain',1,...
    'gram',[],'parameters',sum(cellfun(@numel,F)),...
    'nonzeros',sum(cellfun(@nnz,F)),'rule',[]);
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
    m.gram=mv_gram(F,c);
end
% Optional training-only support reduction. Keep the solver trace intact.
if isfield(o,'sparseCodes') && o.sparseCodes
    shift=[];
    if o.pressCodes,shift=D.warm.pressShift;end
    [m,h.sparsification]=mvmlpc_sparse_codes(m,D.Y,shift);
end
m.dense=size(D.Y,2)*(size(D.Y,1)+1)*prod(cellfun(@(z)size(z,2),D.X));
end
