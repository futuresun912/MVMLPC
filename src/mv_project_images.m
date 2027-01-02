function Q=mv_project_images(raw,map)
%MV_PROJECT_IMAGES Apply saved image PCA coordinates from the archived benchmark.
% Q=mv_project_images(raw,'data/pascal07_1.mat') uses the model's split.
% For batches reuse map=load(file,'mu','basis'). Input order is DenseHue,
% DenseSift, Gist, Hsv, Rgb, Lab. Pass the returned views to mvmlpc_apply.
if ischar(map)||(isstring(map)&&isscalar(map)),map=load(char(map),'mu','basis');end
if ~isstruct(map)||~isscalar(map)||~all(isfield(map,{'mu','basis'}))||...
        ~iscell(map.mu)||~iscell(map.basis)||numel(map.mu)~=6||numel(map.basis)~=6
    error('MV:imageMap','Expected a split file or six fitted means and bases.');
end
if ~iscell(raw)||~isvector(raw)||numel(raw)~=6||isempty(raw{1})
    error('MV:imageViews','Supply six aligned raw image views.');
end
d=[100 1000 512 4096 4096 4096];n=size(raw{1},1);Q=cell(1,6);
for v=1:6
    a=raw{v};u=map.mu{v};b=map.basis{v};
    if ~isnumeric(a)||~isreal(a)||~isequal(size(a),[n d(v)])
        error('MV:imageViews','Expected a real %d by %d descriptor for view %d.',n,d(v),v);
    end
    if ~isnumeric(u)||~isreal(u)||~isvector(u)||numel(u)~=d(v)||...
            ~isnumeric(b)||~isreal(b)||~ismatrix(b)||isempty(b)||size(b,1)~=d(v)
        error('MV:imageMap','Invalid mean or basis shape for view %d.',v);
    end
    u=single(full(u(:)'));b=single(full(b));
    if any(~isfinite(u))||any(~isfinite(b(:)))
        error('MV:imageMap','Nonfinite parameters in view %d.',v);
    end
    Q{v}=zeros(n,size(b,2),'single');
    for first=1:512:n
        rows=first:min(n,first+511);
        z=single(full(a(rows,:)));
        if any(~isfinite(z(:)))||(v~=3&&any(z(:)<0))
            error('MV:imageViews','Invalid descriptor value in view %d.',v);
        end
        if v~=3
            % Match the double row sums and single square roots in Python.
            z=double(z);total=sum(z,2);total(total==0)=1;
            z=sqrt(single(z./total));
        end
        Q{v}(rows,:)=(z-u)*b;
    end
end
end
