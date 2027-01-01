function replay_balance(raw,out)
% Replay using saved scores. Omit post-hoc comparisons to the paper here.
if ~exist(out,'dir'),mkdir(out);end
files=dir(fullfile(raw,'*_*_*_*.mat'));
root=fileparts(fileparts(mfilename('fullpath')));
prev='';
for i=1:numel(files)
    dest=fullfile(out,files(i).name);
    if exist(dest,'file')==2,continue;end
    if ~isempty(regexp(files(i).name,'_(global|local|ridge)\.mat$','once')),continue;end
    d=load(fullfile(raw,files(i).name),'name','I','J','T','gv','lv','gain','rule','S','split');
    file=d.name;
    if any(strcmp(file,{'mirflickr','pascal07'})),file=sprintf('%s_%d',file,d.split);end
    if ~strcmp(file,prev),a=load(fullfile(root,'data',[file '.mat']),'Y');Y=a.Y;prev=file;end
    sv=d.gv+d.gain*d.lv;
    [rule,utility]=mv_balance(Y(d.I,:),Y(d.J,:),sv,d.rule);
    H=mlpc_decide(d.S,rule);
    metric=mlpc_metrics(Y(d.T,:),d.S,H);
    save(dest,'rule','H','metric','utility','-v7');
end
end
