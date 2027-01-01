function transfer_split(name,split,out)
% Five paired models, fixed compact design, two training budgets.
% Neither the paper targets nor test labels enter this function's fitting.
if nargin<3,out='runs';end
if ~exist(out,'dir'),mkdir(out);end
dest=fullfile(out,sprintf('%s_%d.mat',name,split));
if exist(dest,'file')==2,return;end
[X,Y,I,J,T]=mv_data(name,split,true);
ix=@(i)cellfun(@(a)a(i,:),X,'UniformOutput',false);
o=transfer_options(name,split);
arms={'TT','TR','CP','global','noLocal'};
rows=struct();t=cputime;
[D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
U=mv_transform(ix(T),D.maps);
for phase=1:2
    if phase==2
        clear D Q U
        [D,U]=mv_design(ix([I;J]),Y([I;J],:),ix(T),o);
    end
    for j=1:numel(arms)
        key=arms{j};a=o;
        if j<=3,a.format=key;end
        if j==4,a.part='global';end
        if j==5
            m=joint;h=jointHistory;m.opt.gains=0;
        else
            [m,h]=mv_train(D,a);
            if j==1,joint=m;jointHistory=h;end
        end
        if phase==1
            [gv,lv]=mv_scores(m,Q);
            [m,~]=mv_validate(m,D.Y,Y(J,:),gv,lv);
            r=struct('gain',m.gain,'rule',m.rule,'gv',gv,'lv',lv,...
                'val',gv+m.gain*lv,'objective',h.objective,'zero',h.zero);
            [g,l]=mv_scores(m,U);
            r.test=g+m.gain*l;r.H=mlpc_decide(r.test,m.rule);
        else
            r=rows.(key);m.rule=r.rule;m.gain=r.gain;
            [g,l]=mv_scores(m,U);
            r.refit=g+m.gain*l;r.H80=mlpc_decide(r.refit,m.rule);
            r.objective80=h.objective;
        end
        rows.(key)=r;
    end
end
cpu=cputime-t;
tmp=[tempname(out) '.mat'];
save(tmp,'name','split','I','J','T','rows','cpu','-v7');movefile(tmp,dest);
fprintf('%s split %d in %.2f CPU seconds, TT gain %.2f\n',name,split,cpu,rows.TT.gain);
end
