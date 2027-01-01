function [X,Y,I,J,T]=mv_data(name,split,multi)
% Return the original row order and immutable one-based split indices.
root=fileparts(fileparts(mfilename('fullpath')));
suffix='';
if any(strcmp(name,{'mirflickr','pascal07'})),suffix=sprintf('_%d',split);end
D=load(fullfile(root,'data',[name suffix '.mat']),'X','Y','perm');
Y=full(double(D.Y));
if iscell(D.X)
    X=reshape(D.X,1,[]);
elseif multi
    switch name
        case 'emotions', w=[64 8];
        case 'plant', w=[20 20 400];
        case 'scene', w=[147 147];
        otherwise, error('MV:dataset','Expected prepared data with multiple views.');
    end
    X=mat2cell(double(D.X),size(Y,1),w);
else
    X={double(D.X)};
end
X=cellfun(@double,X,'UniformOutput',false);
idx=load(fullfile(root,'reference',sprintf('split_%d.csv',size(Y,1))));
idx=idx(:,split); n=numel(idx);
assert(isequal(sort(idx),(1:n)'));
if ~isempty(suffix),assert(isequal(D.perm(:),idx),'PCA partition mismatch.');end
I=idx(1:round(.6*n));J=idx(round(.6*n)+1:round(.8*n));T=idx(round(.8*n)+1:end);
end
