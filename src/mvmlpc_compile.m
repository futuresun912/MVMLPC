function p=mvmlpc_compile(m,tiled,batch)
%MVMLPC_COMPILE Freeze a calibrated ridge or global model for inference.
% Use mvmlpc_infer(p,Q) only. Compression is one-way, so retain the original
% model for diagnostic scores, refitting, recalibration or pruning.
% Pass true as the second argument to allow the optional BLAS tile kernel.
% Pass true for tiled and batch to fuse PRESS code transfer with the view
% map in 256-row blocks when build_mv_batch is available.
% This changes execution only. The model still runs without a compiler.
if nargin<2,tiled=false;end
if nargin<3,batch=false;end
validateattributes(batch,{'logical'},{'scalar'});
validateattributes(tiled,{'logical'},{'scalar'});
if ~isstruct(m) || ~isfield(m,'opt') || isempty(m.rule) || ...
        ~(isfield(m,'codeMap') || strcmp(m.opt.part,'global'))
    error('MV:compile','Expected a calibrated ridge or global model.');
end
p=struct('kind','compiled','F',{m.F},'shape',m.shape,'rule',m.rule,...
    'maps',{m.maps},'gain',m.gain,'opt',struct('part',m.opt.part));
p.F{end}=m.F{end}(end,:);
if p.gain~=0 && ~strcmp(p.opt.part,'global')
    p.codeMap=m.codeMap;
else
    p.gain=0;
end
% The fast path applies to dense compact maps with fused whitening. For
% words, PRESS, plain linear and uncompressed features keep the standard map.
p.fused=all(cellfun(@(x)isfield(x,'fused') && x.fused,p.maps));
if ~p.fused,return;end
if tiled,p.tiled=true;end
if batch && tiled && p.gain~=0 && isfield(p.codeMap,'response') && ...
        isfield(p.codeMap.response,'hybrid') && p.codeMap.response.hybrid && ...
        ~isempty(p.codeMap.response.anchors)
    p.batch=true;
end
for v=1:numel(p.maps)
    a=p.maps{v};k=size(a.landmarks,2);
    a.norm2=sum(a.landmarks.^2,2);
    % The bottom block already went into white and offset in mv_compact_map.
    a.reduce=a.reduce(1:k,:);
    if ~a.clip && isscalar(a.scale) && numel(a.center)==a.d && ...
            isequal(a.proj,eye(a.d,k))
        a.center=a.center(1:k);
        a.proj=[];
    end
    p.maps{v}=a;
end
end
