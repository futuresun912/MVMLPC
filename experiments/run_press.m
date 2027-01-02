function run_press(out,names,splits)
%RUN_PRESS Paired personalization experiment on the V4 tensor factors.
% Run setup_mvmlpc first. Use a fresh directory if any inputs change.
if nargin<1,out='press_runs';end
if nargin<2,names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3,splits=1:5;end
if ~exist(out,'dir'),mkdir(out);end
for j=1:numel(names)
    for k=splits
        one(names{j},k,out);
    end
end
end

function one(name,split,out)
o=press_options(name,split);version=5;
dest=fullfile(out,sprintf('%s_%d.mat',name,split));
if exist(dest,'file')
    f=load(dest,'name','split','version','o');
    assert(strcmp(f.name,name)&&f.split==split&&f.version==version&&isequal(mv_options(f.o),o),...
        'Incompatible cached fit. Use a fresh output directory.');
    return
end
[X,Y,I,J,T]=mv_data(name,split,true);
ix=@(id)cellfun(@(x)x(id,:),X,'UniformOutput',false);
V=Y(J,:);Y=Y(I,:);rows=struct();start=cputime;
names={'press','uncorrected','pooled','response','off'};
for phase=1:2
    if phase==1
        [D,Q]=mv_design(ix(I),Y,ix(J),o);
        U=mv_transform(ix(T),D.maps);
    else
        clear D Q U m
        [D,U]=mv_design(ix([I;J]),[Y;V],ix(T),o);
    end
    h=D.warm.leverage;
    stats(phase,:)=[mean(h),max(h),nnz(h>.99)]; %#ok<AGROW>
    A=cellfun(@(z)z(:,1:end-1),D.X,'UniformOutput',false);
    A=horzcat(A{:});
    [F,t]=mv_response_features(A,D.warm,true,zeros(size(D.warm.pressShift)));
    [P,q]=mv_response_features(A,D.warm,true);
    for fmt={'TT','TR','CP'}
        key=fmt{1};a=o;a.format=key;
        [m,history]=mv_train(D,a);
        codes=m.F{end}(1:end-1,:);
        % Change the transfer only, holding the cores and sample codes fixed.
        if phase==1
            r=struct();
            [r.gv,r.press.lv]=mv_scores(m,Q);
            [r.g,r.press.l]=mv_scores(m,U);
            r.objective=history.objective;
        else
            r=rows.(key);
            [r.g80,r.press.l80]=mv_scores(m,U);
            r.objective80=history.objective;
        end
        maps={m.codeMap,fit_map(F,t,codes,a),[],fit_map(P,q,codes,a),[]};
        for j=1:numel(names)
            arm=names{j};
            if phase==1
                if j==1
                    z=r.press;
                else
                    z=struct('lv',local_score(m,Q,maps{j},arm,codes),...
                             'l',local_score(m,U,maps{j},arm,codes));
                end
                calibrated=mv_validate(m,D.Y,V,r.gv,z.lv);
                z.rule=calibrated.rule;z.gain=calibrated.gain;
                z.H=mlpc_decide(r.g+z.gain*z.l,z.rule);
            else
                z=r.(arm);
                if j~=1,z.l80=local_score(m,U,maps{j},arm,codes);end
                z.H80=mlpc_decide(r.g80+z.gain*z.l80,z.rule);
            end
            r.(arm)=z;
        end
        rows.(key)=r;
    end
end
cpu=cputime-start;
tmp=[tempname(out) '.mat'];
save(tmp,'name','version','split','I','J','T','o','stats','rows','cpu','-v7');
movefile(tmp,dest);
fprintf('PASS %s %d, %.2f CPU s, maximum leverage %.6f\n',name,split,cpu,max(stats(:,2)));
end

function z=fit_map(A,t,B,o)
z=mv_code_fit({[A,ones(size(A,1),1)]},B,o.codeRidge);
z.response=t;
end

function L=local_score(m,X,map,arm,B)
n=size(X{1},1);
if strcmp(arm,'off')
    L=zeros(n,size(m.F{1},1));return
elseif strcmp(arm,'pooled')
    b=repmat(mean(B,1),n,1);
else
    m.codeMap=map;
    b=mv_codes(m,X);
end
L=mv_forward(X,m.F,m.shape,b);
end
