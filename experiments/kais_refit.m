function kais_refit(name,multi,split,raw,out)
% Separate 80% experiment. Freeze both rules and the gain before refitting.
% Hyperparameters stay fixed. GCV re-estimates the initialization on I+J.
if ~exist(out,'dir'),mkdir(out);end
family='MLPC';if multi,family='MVMLPC';end
prefix=sprintf('%s_%s_%d_',family,name,split);
dest=@(a)fullfile(out,[prefix a '.mat']);
arms={'TT','TR','CP'};
if all(cellfun(@(a)exist(dest(a),'file')==2,arms)),return;end
[X,Y,I,J,T]=mv_data(name,split,multi);
ix=@(ids)cellfun(@(x)x(ids,:),X,'UniformOutput',false);
frozen=cell(1,3);
for k=1:3
    d=load(fullfile(raw,[prefix arms{k} '.mat']),'opt','I','J','T','gain','rule','gv','lv');
    assert(isequal(I,d.I)&&isequal(J,d.J)&&isequal(T,d.T));
    d.balanced=mv_balance(Y(I,:),Y(J,:),d.gv+d.gain*d.lv,d.rule);
    frozen{k}=d;
end
% Q is transformed but not used in any training equation.
t=cputime;[D,U]=mv_design(ix([I;J]),Y([I;J],:),ix(T),d.opt);
[ids,w]=mv_neighbors(D.X,U,d.opt.k);prep=cputime-t;
for k=1:3
    arm=arms{k}; if exist(dest(arm),'file')==2,continue;end
    d=frozen{k};t=cputime;
    [m,h]=mv_train(D,d.opt);
    [G,L]=mv_scores(m,U,ids,w);
    S=G+d.gain*L;H=mlpc_decide(S,d.rule);Hb=mlpc_decide(S,d.balanced);
    data=struct('method',family,'name',name,'split',split,'arm',arm,'gain',d.gain,...
        'rule',d.rule,'balanced',d.balanced,'H',H,'Hb',Hb,'S',S,'I',I,'J',J,'T',T,...
        'objective',h.objective,'parameters',m.parameters,'nonzeros',m.nonzeros,...
        'prep',prep,'elapsed',cputime-t);
    tmp=[tempname(out) '.mat'];save(tmp,'-struct','data','-v7');movefile(tmp,dest(arm));
    fprintf('%s%s %.3f seconds\n',prefix,arm,data.elapsed);
end
end
