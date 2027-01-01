function run_public(subset,splits,out)
%RUN_PUBLIC Matched public benchmarks, without the supplementary datasets.
%   setup_mvmlpc; run_public('smoke')           % no files or network needed
%   run_public('emotions',1,'spot')            % two tasks on the first split
%   run_public('small')                        % all nine non-image tasks
%   run_public()                               % 11 tasks, five holdouts
% Run tools/prepare_benchmarks.py first, except for the synthetic smoke test.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1,subset='all';end
if nargin<2,splits=1:5;end
if nargin<3,out=fullfile(root,'rerun');end
validateattributes(splits,{'numeric'},{'real','vector','nonempty','integer','>=',1,'<=',5});
singleNames={'birds','emotions','genbase','medical','rcv1s2','yeast'};
multiNames={'emotions','plant','scene'};
switch char(subset)
    case 'smoke'
        synthetic_smoke();
        return
    case 'emotions'
        singleNames={'emotions'};
        multiNames={'emotions'};
    case 'all'
        multiNames=[multiNames,{'pascal07','mirflickr'}];
    case 'small'
        % The two lists already contain every task without image PCA.
    otherwise
        error('MVMLPC:subset','Choose smoke, emotions, small or all.');
end
for multi=0:1
    if multi,names=multiNames;else,names=singleNames;end
    for i=1:numel(names)
        for s=reshape(splits,1,[])
            kais_split(names{i},multi,s,out);
        end
    end
end
end

function synthetic_smoke()
% All three formats see the same synthetic data. No test labels enter fitting.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(312,'twister');
A=randn(100,8);B=randn(100,6);
Y=double([A(:,1)+B(:,1),A(:,2).*B(:,2),B(:,3)-A(:,3)]>0);
for fmt={'TT','TR','CP'}
    opt=struct('format',fmt{1},'mode','linear','maxIter',4);
    [m,h]=mvmlpc_train({A(1:60,:),B(1:60,:)},Y(1:60,:),...
        {A(61:80,:),B(61:80,:)},Y(61:80,:),opt);
    [S,H]=mvmlpc_apply(m,{A(81:end,:),B(81:end,:)});
    assert(isequal(size(S),[20,3])&&all(isfinite(S(:)))&&all(diff(h.objective)<=1e-9));
    q=mlpc_metrics(Y(81:end,:),S,H);
    fprintf('Synthetic %s smoke test passed. Micro F1 %.4f\n',fmt{1},q.micro);
end
end
