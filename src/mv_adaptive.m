function [m,val]=mv_adaptive(m,Y,V,G,L,native)
%MV_ADAPTIVE Fit one bounded local gain and a pooled validation rule.
% Interpret opt.gains as interval endpoints. Use [0 0] for the ablation.
% No calibration examples or data-dependent state beyond gain/rule at test.
if nargin<6,native=true;end
native=native && exist('mlpc_counts_v11_mex','file')==3;
Y=full(double(Y));V=full(double(V));G=full(double(G));L=full(double(L));
if isempty(Y)||isempty(V)||~isequal(size(G),size(L),size(V))||size(Y,2)~=size(V,2)||...
        ~isreal(G)||~isreal(L)||any(~isfinite(G(:)))||any(~isfinite(L(:)))||...
        any(V(:)~=0&V(:)~=1)||any(Y(:)~=0&Y(:)~=1)
    error('MV:adaptive','Expected finite scores and aligned binary labels.');
end
if strcmp(m.opt.part,'both')
    a=min(m.opt.gains);b=max(m.opt.gains);
    e=L(:)'*L(:);
    if e>0,a=max(a,min(b,L(:)'*(V(:)-G(:))/e));end
    m.gain=a;
else
    m.gain=1;
end
S=G+m.gain*L;
[n,d]=size(V);
mu=mean(Y,1);relative=(mu+.01)/mean(mu+.01);
force=logical(all(any(Y,2)));
row=sum(V,2);col=sum(V,1)';total=sum(col);
grid=[.01 .02 .035 .05:.025:.50 .55 .60 .65 .75 1 2];
threshold=repmat(grid,d,1);k=numel(grid);
rho=[0 .3 .6 .85];power=[0 .2 .4 .6];
count=numel(rho)*numel(power);
score=zeros(count,k);invs=zeros(count,d);bias=invs;
j=0;
for r=rho
    for a=power
        j=j+1;
        scale=relative.^a;
        invs(j,:)=1./scale;bias(j,:)=r*mu./scale;
        M=(S-r*mu)./scale;
        if native
            [N,T,P,U]=mlpc_counts_v11_mex(M,V,threshold,force);
        else
            N=zeros(n,k);T=N;P=zeros(d,k);U=P;
            for h=1:k
                H=mlpc_decide(M,struct('threshold',grid(h),'atleastone',force));
                hit=H.*V;
                N(:,h)=sum(H,2);T(:,h)=sum(hit,2);
                P(:,h)=sum(H,1)';U(:,h)=sum(hit,1)';
            end
        end
        acc=mean(T./max(1,row+N-T),1);
        macro=mean(2*U./max(1,col+P),1);
        micro=2*sum(U,1)./max(1,total+sum(P,1));
        score(j,:)=(acc+3*macro+micro)/5;
    end
end
% Pool the signed margins across near-optimal candidates. Temperature
% decays as 1/sqrt(n). Averaging is folded into a single affine rule.
weights=exp((score-max(score(:)))*(10*sqrt(n)));
weights=weights/sum(weights(:));
mass=sum(weights,2)';
scale=1./(mass*invs);
offset=(mass*bias).*scale;
cut=sum(weights,1)*grid';
m.rule=struct('threshold',repmat(cut,1,d),'offset',offset,...
    'scale',scale,'atleastone',force);
% A common margin can suppress rare labels entirely. Allow an extra
% positive decision at a validation quantile for labels with fewer than
% 12 expected positives. Never split a tie or displace the fallback class.
if m.opt.tailCoverage>0
    count=round(n*mu*m.opt.tailCoverage);
    rare=find(n*mu<12 & count>0 & count<n);
    tail=inf(1,d);
    for col=reshape(rare,1,[])
        z=sort((S(:,col)-offset(col))/scale(col),'descend');
        k=count(col);
        if z(k)>z(k+1) && z(k)<cut,tail(col)=z(k);end
    end
    if any(isfinite(tail)),m.rule.tail=tail;end
end
% V6 shrinks the best per-label validation F1 cut toward the pooled cut.
% Smaller validation sets get stronger shrinkage. The gain, force and
% rare-label fallback remain those of the pooled calibration.
if isfield(m.opt,'stableCut') && m.opt.stableCut
    m.rule=mv_calibrate7(m.rule,S,V);
elseif isfield(m.opt,'labelShrink') && m.opt.labelShrink
    [z,id]=sort(S,1,'descend');
    offsets=(0:d-1)*n;
    positives=sum(V,1);
    tp=cumsum(V(id+offsets),1);
    f1=2*tp./((1:n)'+positives);
    % Evaluate complete tie groups. On equal F1 choose the higher cut.
    f1([z(1:end-1,:)==z(2:end,:);false(1,d)])=-Inf;
    [~,best]=max(f1,[],1);
    labelCut=(z(best+offsets)-offset)./scale;
    use=positives>0 & positives<n & z(1,:)>z(end,:) & isfinite(labelCut);
    weight=.5*n/(n+256);
    m.rule.threshold(use)=cut+weight*(labelCut(use)-cut);
end
% AUC sorting is for diagnostics only. Neither the gain nor the cut
% depends on a ranked validation report.
if nargout>1,val=mlpc_metrics(V,S,mlpc_decide(S,m.rule));end
end
