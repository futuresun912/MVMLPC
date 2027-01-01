function [theta,raw]=mv_selectors(W,p,q)
% The equality case of the joint penalty. A zero row admits any unit selector.
validateattributes(p,{'numeric'},{'scalar','finite','positive'});
validateattributes(q,{'numeric'},{'scalar','finite','positive'});
z=abs(W).^(p*q/(p+q)); zero=sum(z,2)==0; z(zero,:)=1;
theta=bsxfun(@rdivide,z,sum(z,2)).^(1/q);
raw=zeros(size(W)); pos=theta>0;raw(pos)=W(pos)./theta(pos);
end
