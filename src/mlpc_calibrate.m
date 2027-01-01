function [rule,value,metrics]=mlpc_calibrate(Ytrain,S,Yval,native)
%MLPC_CALIBRATE Evaluate the same 66 validation rules in threshold batches.
% Keep comparisons on the original scale so exact threshold ties remain
% positive. Each batch bounds temporary logical arrays to about four
% million entries, or one prediction matrix when it exceeds that size.
% build_mvmlpc enables equivalent compressed counts on large arrays.
% Pass false as a fourth input to force the portable reference.
if nargin<4,native=isa(S,'double')&&numel(S)>=4096;end
validateattributes(native,{'logical'},{'scalar'});
native=native && isa(S,'double') && exist('mlpc_counts_v11_mex','file')==3;
if size(S,2)~=size(Ytrain,2)||~isequal(size(S),size(Yval))
    error('MLPC:shape','Target and score dimensions must agree.');
end
Yval=full(double(Yval)); f=mean(Ytrain,1)+.01;
force=full(all(any(Ytrain,2))); best=-inf; prior=full(f/mean(f));
[n,l]=size(S);
bases=[.05 .075 .10 .125 .15 .175 .20 .225 .25 .275 .30 .325 .35 .375 .40 .425 .45 .475 .50 .55 .60 .65];
Hval=logical(Yval); row=sum(Hval,2); col=sum(Hval,1)'; total=sum(col);
if force && ~native
    % The highest raw score is independent of the threshold.
    [~,top]=max(S,[],2); top=(1:n)'+n*(top-1);
end
if issparse(S), S=full(S);end
batch=max(1,min(numel(bases),floor(4e6/max(1,n*l))));
for alpha=[0 .20 .40]
    scale=prior.^alpha;
    for first=1:batch:numel(bases)
        b=bases(first:min(numel(bases),first+batch-1)); len=numel(b);
        if native
            [count,hr,pred,hc]=mlpc_counts_v11_mex(S,Yval,bsxfun(@times,scale(:),b),logical(force));
        else
            th=bsxfun(@times,scale,reshape(b,1,1,len));
            H=bsxfun(@ge,S,th);
            count=reshape(sum(H,2),n,len);
            if force
                % A zero-prediction row i in plane j must activate top(i).
                ids=find(count==0);
                i=mod(ids(:)-1,n)+1;
                H(top(i)+(ids(:)-i)*l)=true;
                count(ids)=1;
            end
            correct=bsxfun(@and,H,Hval);
            hr=reshape(sum(correct,2),n,len);
            hc=reshape(sum(correct,1),l,len);
            pred=reshape(sum(H,1),l,len);
        end
        acc=sum(hr./max(1,bsxfun(@plus,row,count-hr)),1)/n;
        macro=sum(2*hc./max(1,bsxfun(@plus,col,pred)),1)/l;
        micro=2*sum(hc,1)./max(1,total+sum(pred,1));
        % Strict comparison also preserves the original first-tie rule.
        [v,j]=max(acc+macro+micro);
        if v>best
            best=v; rule=struct('threshold',b(j)*scale,'atleastone',force,'base',b(j),'alpha',alpha);
        end
    end
end
metrics=mlpc_metrics(Yval,S,mlpc_decide(S,rule));
value=(best+metrics.auc)/4;
end
