function [r,utility]=mv_balance(Y,V,S,base)
% Alternative, validation-only calibration for label imbalance.
% Keep S for all rankings. Apply the affine transform only to binary decisions.
% A single pair (offset strength, frequency exponent) is shared by all labels.
Y=full(double(Y));V=full(double(V));
assert(isequal(size(S),size(V))&&size(Y,2)==size(S,2)&&~isempty(V));
assert(all(isfinite(S(:)))&&all(V(:)==0|V(:)==1)&&all(Y(:)==0|Y(:)==1));
frequency=mean(Y,1);f=(frequency+.01)/mean(frequency+.01);force=logical(all(any(Y,2)));
r=base;r.offset=0*frequency; r.scale=ones(size(frequency));
u=mlpc_metrics(V,S,mlpc_decide(S,base));
utility=u.acc+3*u.macro+u.micro;
grid=[.01 .02 .035 .05:.025:.50 .55 .60 .65 .75 1 2];
for rho=[0 .3 .6 .85]
    for a=[0 .2 .4 .6]
        scale=f.^a;offset=rho*frequency;
        M=(S-offset)./scale;
        if exist('mlpc_counts_v11_mex','file')==3
            [N,T,P,U]=mlpc_counts_v11_mex(M,V,repmat(grid,numel(frequency),1),force);
        else
            N=zeros(size(V,1),numel(grid));T=N;P=zeros(numel(frequency),numel(grid));U=P;
            for k=1:numel(grid)
                H=mlpc_decide(M,struct('threshold',grid(k),'atleastone',force));
                N(:,k)=sum(H,2);T(:,k)=sum(H.*V,2);P(:,k)=sum(H,1)';U(:,k)=sum(H.*V,1)';
            end
        end
        acc=mean(T./max(1,sum(V,2)+N-T),1);
        macro=mean(2*U./max(1,sum(V,1)'+P),1);
        micro=2*sum(U,1)./max(1,sum(V(:))+sum(P,1));
        [v,k]=max(acc+3*macro+micro);
        if v>utility+1e-12
            r=struct('threshold',grid(k)*ones(size(frequency)),'offset',offset,...
                'scale',scale,'atleastone',force,'base',grid(k),'alpha',a);
            utility=v;
        end
    end
end
end
