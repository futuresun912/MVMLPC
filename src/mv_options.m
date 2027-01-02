function o=mv_options(user)
% Defaults for the compact, validation-calibrated variant.
o=struct('format','TT','mode','lift','part','both','penalty','exclusive',...
    'p',2,'q',2,'lambda1',.03,'lambda2',.2,'maxIter',15,'tol',1e-4,...
    'cache',true,'fastProx',true,'seed',17,'rank',[],'k',5,...
    'gains',[.05 .25 .5 1],'ridge',[.06 .25 1],'warm',true,'compact',true,'balance',false,...
    'transfer','weber','codeRidge',.1,'standardizeRank',false,'adaptive',false,'tailCoverage',0,'fastDesign',false,...
    'responseCodes',false,'pressCodes',false,'fastFit',false,'leanDesign',false,'fastSweep',false,'labelShrink',false,'sparseCodes',false,...
    'landmarkLimit',[],'fastPress',false,'stableCut',false);
if nargin==0,return;end
if ~isstruct(user)||~isscalar(user),error('MV:options','Expected one options structure.');end
keys=fieldnames(user);
for j=1:numel(keys)
    if ~isfield(o,keys{j}),error('MV:options','Unknown field %s.',keys{j});end
    o.(keys{j})=user.(keys{j});
end
for a={'mode','part','format','penalty','transfer'},o.(a{1})=char(o.(a{1}));end
assert(any(strcmp(o.transfer,{'weber','ridge'})));
validateattributes(o.tailCoverage,{'numeric'},{'real','scalar','>=',0,'<=',1});
validateattributes(o.codeRidge,{'numeric'},{'real','finite','scalar','positive'});
assert(any(strcmp(o.part,{'local','global','both'}))&&any(strcmp(o.format,{'TT','TR','CP'})));
assert(any(strcmp(o.mode,{'pca','lift','linear','image','press'}))&&any(strcmp(o.penalty,{'exclusive','ridge'})));
for a={'p','q','maxIter','k'},validateattributes(o.(a{1}),{'numeric'},{'real','scalar','integer','finite','positive'});end
assert(ismember(o.p,[1,2])&&ismember(o.q,[1,2]));
for a={'cache','fastProx','warm','compact','balance','standardizeRank','adaptive','fastDesign','responseCodes','pressCodes','fastFit','leanDesign','fastSweep','labelShrink','sparseCodes','fastPress','stableCut'},validateattributes(o.(a{1}),{'logical'},{'scalar'});end
if ~isempty(o.landmarkLimit)
    validateattributes(o.landmarkLimit,{'numeric'},{'real','finite','integer','scalar','positive'});
    o.landmarkLimit=double(o.landmarkLimit);
end
if o.stableCut && (~o.adaptive || o.labelShrink)
    error('MV:stableCut','Use stableCut with adaptive=true and labelShrink=false.');
end
if o.labelShrink && ~o.adaptive
    error('MV:labelShrink','Use labelShrink with adaptive calibration.');
end
if o.sparseCodes && ~(o.responseCodes && ...
        strcmp(o.part,'both') && strcmp(o.penalty,'exclusive') && o.p==2 && o.q==2)
    error('MV:sparseCodes','Sparsification needs joint, exclusive response codes with p=q=2.');
end
if o.pressCodes && ~o.responseCodes
    error('MV:pressCodes','PRESS transfer requires responseCodes=true.');
end
if o.responseCodes && (~o.warm || ~strcmp(o.transfer,'ridge'))
    error('MV:response','Response codes need warm=true and ridge transfer.');
end
for a={'lambda1','lambda2','tol'},validateattributes(o.(a{1}),{'numeric'},{'real','scalar','finite','nonnegative'});end
validateattributes(o.seed,{'numeric'},{'real','scalar','integer','nonnegative','<=',2^32-1});
validateattributes(o.gains,{'numeric'},{'nonempty','real','vector','finite','nonnegative'});
validateattributes(o.ridge,{'numeric'},{'nonempty','real','vector','finite','positive'});
if ~isempty(o.rank)
    validateattributes(o.rank,{'numeric'},{'real','vector','integer','finite','positive'});
    if o.warm&&~isscalar(o.rank),error('MV:rank','Warm rank is the number of shared output directions.');end
end
end
