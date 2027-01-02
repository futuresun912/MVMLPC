function cache_profiles(name,split,out,response)
%CACHE_PROFILES Reuse a development design across six fitted tensor models.
% Calibration uses I/J only. Save the two additive score components so a
% separate audit can verify both decisions and the local contribution.
if nargin<4,response=false;end
if response
    o=response_options(name,split);version=4;
else
    o=adaptive_options(name,split);version=3.3;
end
dest=fullfile(out,sprintf('%s_%d.mat',name,split));
if exist(dest,'file')==2
    old=load(dest,'name','split','o','version');
    if isfield(old,'version')&&old.version==version&&strcmp(old.name,name)&&...
            isequal(old.split,split)&&isequal(mv_options(old.o),o),return;end
    error('MV:profile','Settings differ. Use a new output directory.');
end
[X,Y,I,J,T]=mv_data(name,split,true);
ix=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
V=Y(J,:);Y=Y(I,:);
arms={'TT','TR','CP','globalTT','globalTR','globalCP'};
rows=struct();t=cputime;
[D,Q]=mv_design(ix(I),Y,ix(J),o);
U=mv_transform(ix(T),D.maps);
for phase=1:2
    if phase==2
        clear D Q U m
        [D,U]=mv_design(ix([I;J]),[Y;V],ix(T),o);
    end
    % Control for the label subspace and ridge map before perturbation.
    if phase==1
        w.gv=warm_scores(D.warm,Q);w.g=warm_scores(D.warm,U);
        model.opt=o;model.opt.gains=0;
        model=mv_validate(model,Y,V,w.gv,zeros(size(w.gv)));
        w.gain=0;w.rule=model.rule;
    else
        w.g80=warm_scores(D.warm,U);
        rows.warm=w;
    end
    for j=1:numel(arms)
        key=arms{j};a=o;
        a.format=key(end-1:end);
        if j>3,a.part='global';end
        [m,h]=mv_train(D,a);
        if phase==1
            r=struct();
            [r.gv,r.lv]=mv_scores(m,Q);
            [m,r.validation]=mv_validate(m,Y,V,r.gv,r.lv);
            r.gain=m.gain;r.rule=m.rule;r.objective=h.objective;
            if j<=3
                disabled=m;disabled.opt.gains=0;
                disabled=mv_validate(disabled,Y,V,r.gv,r.lv);
                rows.(['noLocal' key])=struct('gain',disabled.gain,'rule',disabled.rule);
                clear disabled
            end
            [r.g,r.l]=mv_scores(m,U);
            if response && j<=3
                % Isolate code transfer with exactly the same fitted cores.
                linear=m;linear.opt.responseCodes=false;
                linear.codeMap=mv_code_fit(D.X,m.F{end}(1:end-1,:),o.codeRidge);
                [~,r.linearV]=mv_scores(linear,Q);
                linear=mv_validate(linear,Y,V,r.gv,r.linearV);
                r.linearGain=linear.gain;r.linearRule=linear.rule;
                [~,r.linear]=mv_scores(linear,U);
                clear linear
            end
            r.H=mlpc_decide(r.g+r.gain*r.l,r.rule);
        else
            r=rows.(key);r.objective80=h.objective;
            [r.g80,r.l80]=mv_scores(m,U);
            if response && j<=3
                linear=m;linear.opt.responseCodes=false;
                linear.codeMap=mv_code_fit(D.X,m.F{end}(1:end-1,:),o.codeRidge);
                [~,r.linear80]=mv_scores(linear,U);
                clear linear
            end
            r.H80=mlpc_decide(r.g80+r.gain*r.l80,r.rule);
        end
        rows.(key)=r;
    end
end
cpu=cputime-t;
tmp=[tempname(out) '.mat'];
save(tmp,'name','split','I','J','T','rows','cpu','o','version','-v7');
movefile(tmp,dest);
fprintf('%s split %d in %.2f CPU seconds\n',name,split,cpu);
end

function s=warm_scores(warm,Z)
b=Z{1}*warm.W{1};
for i=2:numel(Z),b=b+Z{i}*warm.W{i};end
s=b*warm.U'+warm.mu;
end
