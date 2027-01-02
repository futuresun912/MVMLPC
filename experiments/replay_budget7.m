function replay_budget7(file,raw,names)
%REPLAY_BUDGET7 Recalibrate the V5 PRESS scores with V7 on validation only.
% The full basis, tensor path and local gain are identical to V6.
% Hold out the test labels until after both prediction rules are fixed.
if nargin<1,file='budget_replay.csv';end
if nargin<2,raw='press_runs';end
if nargin<3,names={'emotions','plant','scene','pascal07','mirflickr'};end
root=fileparts(fileparts(mfilename('fullpath')));
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'protocol,dataset,split,format,gain,acc,auc,macro_f1,micro_f1\n');
for i=1:numel(names)
    name=names{i};
    for k=1:5
        suffix='';
        if ismember(name,{'mirflickr','pascal07'}),suffix=sprintf('_%d',k);end
        d=load(fullfile(raw,sprintf('%s_%d.mat',name,k)));
        assert(d.version==5 && d.split==k && strcmp(d.name,name));
        x=load(fullfile(root,'data',[name suffix '.mat']),'Y');
        Y=full(double(x.Y));clear x
        idx=load(fullfile(root,'reference',sprintf('split_%d.csv',size(Y,1))));
        assert(isequal([d.I(:);d.J(:);d.T(:)],idx(:,k)));
        assert(numel(d.I)==round(.6*size(Y,1)) && numel(d.T)==size(Y,1)-round(.8*size(Y,1)));
        assert(isequal(mv_options(d.o),press_options(name,k)));
        for fmt={'TT','TR','CP'}
            r=d.rows.(fmt{1});
            m.opt=budget_options(name,k,fmt{1});
            z=mv_adaptive(m,Y(d.I,:),Y(d.J,:),r.gv,r.press.lv);
            assert(abs(z.gain-r.press.gain)<1e-10);
            phase={'press','refit_press'};suffixes={'','80'};
            for j=1:2
                tail=suffixes{j};
                a=r.(['g' tail])+z.gain*r.press.(['l' tail]);
                b=mlpc_decide(a,z.rule);
                v=mlpc_metrics(Y(d.T,:),a,b);
                fprintf(fid,'%s,%s,%d,%s',phase{j},name,k,fmt{1});
                fprintf(fid,',%.17g',[z.gain v.acc v.auc v.macro v.micro]);fprintf(fid,'\n');
            end
        end
        fprintf('PASS replay %s %d\n',name,k);
    end
end
end
