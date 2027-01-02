function Z=mv_transform(X,maps,fast)
% Apply saved view transforms to queries, without dependence on query batch.
% The optional prediction path skips identity projections and fuses RBFs.
if nargin<3,fast=false;end
native=fast && exist('mv_rbf_mex','file')==3;
[X,~,d]=mv_views(X);
if numel(X)~=numel(maps),error('MV:views','Different number of views.');end
Z=cell(size(X));
for i=1:numel(X)
    m=maps{i}; a=X{i};
    if d(i)~=m.d,error('MV:features','Incorrect width of view %d.',i);end
    if strcmp(m.kind,'press')
        b=mlpc_yeast_v5_map(a,m.press)/m.rms;
    elseif strcmp(m.kind,'words')
        b=a*spdiags(m.idf(:),0,m.d,m.d);
        b=spdiags(1./max(1e-12,sqrt(full(sum(b.^2,2)))),0,size(b,1),size(b,1))*b;
        if ~isempty(m.proj),b=full(b*m.proj);end
    else
        if fast && ~isempty(m.landmarks) && ~m.clip && isscalar(m.scale) && ~isempty(m.proj) && ...
                size(m.proj,2)<=m.d && numel(m.center)==m.d && ...
                nnz(m.proj)==size(m.proj,2) && all(m.proj(1:m.d+1:end)==1)
            % Image maps retain only the leading columns of the input PCs.
            k=size(m.proj,2);
            b=(full(a(:,1:k))-m.center(1:k))/m.scale;
        elseif issparse(a)&&~isempty(m.proj)&&~m.clip&&isscalar(m.scale)
            % Project before centering to keep wide query matrices sparse.
            b=(a*m.proj-m.center*m.proj)/m.scale;
        else
            b=(full(a)-m.center)./m.scale;
            if m.clip,b=min(5,max(-5,b));end
            if ~isempty(m.proj),b=b*m.proj;end
        end
        b=b/m.rms;
        if ~isempty(m.landmarks)
            if native
                K=mv_rbf_mex(sum(b.^2,2),sum(m.landmarks.^2,2),2*b*m.landmarks');
            else
                D=max(0,sum(b.^2,2)+sum(m.landmarks.^2,2)'-2*b*m.landmarks');
                K=(exp(-D)+exp(-.25*D))*.5;
            end
            if isfield(m,'fused') && m.fused
                % No full width whitened output or concatenated feature array.
                b=sqrt(.30)*(b*m.reduce(1:size(b,2),:))+sqrt(.70)*(K*m.white-m.offset);
                Z{i}=[b/sqrt(numel(X)),ones(size(b,1),1)];
                continue
            end
            b=[sqrt(.30)*b,sqrt(.70)*((K*m.white)-m.offset)];
        end
    end
    b=b/sqrt(numel(X));
    if isfield(m,'reduce'),b=b*m.reduce;end
    Z{i}=[b,ones(size(b,1),1)];
end
end
