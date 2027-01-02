function [X,n,d] = mv_views(X)
% Validate paired views without turning a sparse bag of words into dense data.
if ~iscell(X) || isempty(X) || ~isvector(X)
    error('MVMLPC:views','X must be a nonempty cell vector of feature matrices.');
end
X = reshape(X,1,[]); n = size(X{1},1); d = zeros(1,numel(X));
for v = 1:numel(X)
    x = X{v};
    if ~(isnumeric(x) || islogical(x)) || ~isreal(x) || isempty(x) || ...
            ~ismatrix(x) || size(x,1)~=n || ...
            (~issparse(x) && any(~isfinite(x(:)))) || ...
            (issparse(x) && any(~isfinite(nonzeros(x))))
        error('MVMLPC:views','View %d must be finite, real, and have %d rows.',v,n);
    end
    X{v} = double(x);
    d(v) = size(x,2);
end
end
