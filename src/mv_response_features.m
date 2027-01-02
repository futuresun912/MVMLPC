function [A,t]=mv_response_features(X,t,fit,shift)
%MV_RESPONSE_FEATURES Lift centered ridge-initializer coordinates for B.
% Fit on the training split only. Offsets in warm.W cancel under centering.
% V4 uses radial features for reduced rank and a piecewise quadratic lift
% at full rank. V5 combines the two using the optional training shift.
if nargin<3,fit=false;end
if fit
    warm=t;
    if isempty(warm),error('MV:response','A ridge warm start is required.');end
    w=cellfun(@(c)c(1:end-1,:),warm.W,'UniformOutput',false);
    t=struct('projection',vertcat(w{:}),'anchors',[]);
end
u=X*t.projection;
% The shift is a training-only input. No per-row correction is deployed.
% A zero shift gives a matched basis control without leave-one-out fitting.
if nargin>=4
    if ~isequal(size(shift),size(u)) || ~isreal(shift) || any(~isfinite(shift(:)))
        error('MV:pressShift','Expected finite offsets matching the response coordinates.');
    end
    u=u+shift;
    if fit,t.hybrid=true;end
end
hybrid=isfield(t,'hybrid') && t.hybrid;
if fit
    n=size(X,1);
    t.center=mean(u,1);
    t.scale=max(1e-10,norm(u-t.center,'fro')/sqrt(n));
end
u=(u-t.center)/t.scale;
if fit && (hybrid || size(warm.U,2)<size(warm.U,1))
    % One training example at the midpoint of each equal-mass radius bin.
    count=min(128,n);
    [~,order]=sort(sum(u.^2,2));
    p=1+floor(((1:count)-.5)*n/count);
    t.anchors=u(order(p),:);
end
if isempty(t.anchors)
    A=[u,abs(u),u.^2];
else
    q=t.anchors;
    D=max(0,sum(u.^2,2)+sum(q.^2,2)'-2*(u*q'));
    if hybrid
        A=[u,abs(u),u.^2,exp(-D)];
    else
        A=exp(-4*D);
    end
end
end
