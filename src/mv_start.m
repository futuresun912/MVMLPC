function [F,c]=mv_start(X,Y,opt,warm)
% A ridge warm start realized by tensor paths, with trainable perturbations.
% TT/TR route additive view outputs from the constant channel. CP has one
% term per view and output direction plus a learned intercept term.
n=size(Y,1); L=size(Y,2); V=numel(X);
c.cp=strcmp(opt.format,'CP');c.o=1+strcmp(opt.format,'TR');
d=cellfun(@(z)size(z,2),X); F=cell(1,V+2);
if isempty(warm)
    r=reshape(opt.rank,1,[]);
    if isempty(r),r=min(8,L);end
    if isscalar(r),r=repmat(r,1,V+1);end
    if numel(r)~=V+1||(c.cp&&any(r~=r(1))),error('MV:rank','Rank shape does not match the factorization.');end
    c.r=r;
    F{1}=randn(L,r(1)*c.o)/sqrt(r(1)*c.o);
    for i=1:V
        width=r(i);
        if ~c.cp,width=width*r(i+1);end
        scale=max(norm(X{i},'fro')/sqrt(n),1e-8);
        F{i+1}=randn(d(i),width)/(scale*sqrt(width/r(i)));
    end
    F{end}=[randn(n,r(end)*c.o)*0.1;randn(1,r(end)*c.o)];
    return
end
U=warm.U; a=size(U,2); weights=warm.W;
if c.cp
    r=V*a+1; c.r=repmat(r,1,V+1);
    F{1}=[repmat(U,1,V),warm.mu'];
    for i=1:V
        C=zeros(d(i),r);C(end,:)=1;
        C(:,(i-1)*a+(1:a))=weights{i};
        F{i+1}=C;
    end
    F{end}=[zeros(n,r);ones(1,r)];
else
    r=a+1; c.r=repmat(r,1,V+1);
    if V==1,c.r(end)=min(5,r);end
    F{1}=[U,warm.mu',zeros(L,(c.o-1)*r)];
    for i=1:V
        b=c.r(i+1);
        C=zeros(d(i),r*b);
        C(end,1:r+1:r*min(r,b))=1;
        C(:,r*(b-1)+(1:a))=weights{i};
        C(end,r*b)=1;
        F{i+1}=C;
    end
    F{end}=zeros(n+1,b*c.o);
    F{end}(end,b)=1;
    if c.o>1
        % Nonzero second boundary path. Its endpoints are independent.
        F{1}(:,r+1:end)=.15*randn(L,r)/sqrt(r);
        F{end}(end,b+1:end)=.05*randn(1,b)/sqrt(b);
    end
end
% All paths can compete, also under the fixed-selector majorization.
for i=1:numel(F)
    eps0=.002;if i==numel(F),eps0=.01;end
    F{i}=F{i}+eps0*randn(size(F{i}))/sqrt(size(F{i},2));
end
if strcmp(opt.part,'local')
    F{end}(1:n,:)=F{end}(1:n,:)+F{end}(end,:);
end
end
