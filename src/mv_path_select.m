function [p,info,controls]=mv_path_select(m,D,Z,V,usePairs)
%MV_PATH_SELECT Calibrate a PRESS model on transformed validation views.
% Internal helper. Use mvmlpc_train_path with raw aligned views.
if nargin<5,usePairs=true;end
V=full(double(V));
if isempty(V) || ~isreal(V) || ~isequal(size(V),[size(Z{1},1),size(D.Y,2)]) || ...
        any(V(:)~=0 & V(:)~=1)
    error('MV:pathValidation','Expected aligned binary validation labels.');
end
o=m.opt;
grid=unique([o.codeRidge .1 .01 .001 .3],'stable');
[B,H]=mv_path_targets(m);
[K,t]=mv_response_features(features(D.X),D.warm,true,D.warm.pressShift);
A=mv_response_features(features(Z),t);
maps=mv_code_path(K,[B H],grid);
r=size(B,2);
[G,~,T]=mv_forward(Z,m.F,m.shape,repmat(m.F{end}(end,:),size(V,1),1));
residual=V-G;
best=Inf;plain=Inf;
mixes=[0 .25 .5];
if isequal(B,H),mixes=0;end
losses=zeros(numel(grid),numel(mixes));
for j=1:numel(grid)
    a=maps{j};U=A*a.W+a.bias;
    L=read(T,U(:,1:r),m);
    if numel(mixes)>1,L2=read(T,U(:,r+1:end),m);else,L2=L;end
    for k=1:numel(mixes)
        x=mixes(k);
        local=(1-x)*L+x*L2;
        gain=project(local,residual,o.gains);
        err=residual-gain*local;
        loss=mean(err(:).^2);losses(j,k)=loss;
        if k==1 && loss<plain
            plain=loss;plainIndex=j;plainLocal=L;
        end
        if loss<best
            best=loss;chosen=j;mix=x;
        end
    end
end
if ~isfinite(best),error('MV:pathLoss','No finite validation loss.');end
if usePairs && numel(Z)>1
    basis=mv_pair_basis(m,D);
    C=mv_pair_scores(Z,basis);
    basis.offset=mean(C,1);C=C-basis.offset;
else
    basis=struct('offset',[]);C=[];
end
m.codeMap=combine(maps{chosen},t,r,mix);
L=read(T,A*m.codeMap.W+m.codeMap.bias,m);
[p,weight]=calibrate(m,D.Y,V,G,L,basis,C);
info=struct('grid',grid,'mixes',mixes,'mse',losses,'codeRidge',grid(chosen),...
    'mix',mix,'pairWeight',weight,'gain',p.gain,'rule',p.rule,'pairOffset',basis.offset);
if nargout>2
    % Refit each validation rule before scoring any test data.
    controls.noPair=calibrate(m,D.Y,V,G,L,[],[]);
    controls.off=calibrate(m,D.Y,V,G,zeros(size(L)),basis,C);
    if mix==0
        controls.plain=p;
    else
        m.codeMap=combine(maps{plainIndex},t,r,0);
        controls.plain=calibrate(m,D.Y,V,G,plainLocal,basis,C);
    end
end
end

function X=features(Z)
views=cellfun(@(z)z(:,1:end-1),Z,'UniformOutput',false);
X=horzcat(views{:});
end

function a=combine(a,t,r,x)
a.W=(1-x)*a.W(:,1:r)+x*a.W(:,r+1:end);
a.bias=(1-x)*a.bias(1:r)+x*a.bias(r+1:end);
a.response=t;
end

function L=read(T,b,m)
for v=numel(T):-1:1
    if m.shape.cp,b=T{v}.*b;else,b=mv_right(T{v},b,m.shape.o);end
end
L=b*m.F{1}';
end

function a=project(L,E,bounds)
den=L(:)'*L(:);a=min(bounds);
if den>0,a=max(a,min(max(bounds),(L(:)'*E(:))/den));end
end

function [p,weight]=calibrate(m,Y,V,G,L,basis,C)
weight=0;
if ~isempty(C)
    E=V-G; E=E-project(L,E,m.opt.gains)*L;
    % A ridge cost of one quarter of the centered pair feature energy.
    energy=C(:)'*C(:);
    if energy>eps*max(1,numel(C))
        weight=(C(:)'*E(:))/(1.25*energy);
        G=G+weight*C;
    end
end
m=mv_adaptive(m,Y,V,G,L);
p=mvmlpc_compile(m,true,true);
if weight~=0
    basis.weight=weight;p.pairTerm=basis;
end
end
