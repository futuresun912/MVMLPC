function check_structure7(file,names,splits)
%CHECK_STRUCTURE7 Compare penalty families and additive paths for V6.
% Same dense start, objective scale and solver budget per penalty pair.
% The additive readout keeps the fitted cores and predicted code fixed.
% Report both frozen-gain and recalibrated-gain controls. Each uses its
% own validation thresholds. No test labels enter training or calibration.
if nargin<1,file='structure7.csv';end
if nargin<2||isempty(names),names={'emotions','plant','scene','pascal07','mirflickr'};end
if nargin<3||isempty(splits),splits=1:5;end
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(file,'w');assert(fid>0);guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['dataset,split,format,penalty,lambda1,lambda2,initial_c_cost,initial_ab_cost,' ...
    'initial_objective,final_objective,sweeps,a_size,a_nnz,b_size,b_nnz,c_size,c_nnz,' ...
    'rows,active_rows,gain,additive_gain,reference_error,acc,auc,macro_f1,micro_f1,' ...
    'fixed_acc,fixed_auc,fixed_macro_f1,fixed_micro_f1,' ...
    'additive_acc,additive_auc,additive_macro_f1,additive_micro_f1\n']);
for d=1:numel(names)
    name=names{d};
    for k=splits
        o=shrink_options(name,k);
        [X,Y,I,J,T]=mv_data(name,k,true);
        ix=@(i)cellfun(@(x)x(i,:),X,'UniformOutput',false);
        [D,Q]=mv_design(ix(I),Y(I,:),ix(J),o);
        U=mv_transform(ix(T),D.maps,true);
        clear ix X
        for fmt={'TT','TR','CP'}
            o.format=fmt{1};
            rng(o.seed,'twister');F=mv_start(D.X,D.Y,o,D.warm);
            assert(all(cellfun(@(f)nnz(f)==numel(f),F)));
            alt=o;alt.penalty='ridge';
            num=blocks(F,o);den=blocks(F,alt);
            alt.lambda1=o.lambda1*num(1)/den(1);
            alt.lambda2=o.lambda2*num(2)/den(2);
            for opt={o,alt}
                a=opt{1};
                cost=[a.lambda1 a.lambda2].*blocks(F,a);
                [m,h]=mv_train(D,a);
                if strcmp(a.penalty,'exclusive'),initial=h.objective(1);end
                assert(abs(h.objective(1)-initial)<=1e-10*max(initial,1));
                assert(all(diff(h.objective)<=1e-8));
                [G,L,b]=mv_scores(m,Q);
                m=mv_validate(m,D.Y,Y(J,:),G,L);
                [g,l]=reduced(m,Q,b);
                fixed=m;fixed.opt.gains=m.gain;
                fixed=mv_validate(fixed,D.Y,Y(J,:),g,l);
                assert(fixed.gain==m.gain);
                additive=mv_validate(m,D.Y,Y(J,:),g,l);
                err=verify_paths(m,Q,b,g,l);
                [G,L,b]=mv_scores(m,U);[g,l]=reduced(m,U,b);
                scores=[evaluate(m,Y(T,:),G,L),evaluate(fixed,Y(T,:),g,l),...
                    evaluate(additive,Y(T,:),g,l)];
                sizes=cellfun(@numel,m.F);nonzero=cellfun(@nnz,m.F);
                groups=sum(cellfun(@(x)size(x,1),m.F));
                active=sum(cellfun(@(x)nnz(any(x~=0,2)),m.F));
                row=[a.lambda1 a.lambda2 cost h.objective(1) h.objective(end) h.iterations ...
                    sizes(1) nonzero(1) sizes(end) nonzero(end) ...
                    sum(sizes(2:end-1)) sum(nonzero(2:end-1)) groups active ...
                    m.gain additive.gain err scores];
                fprintf(fid,'%s,%d,%s,%s',name,k,o.format,a.penalty);
                fprintf(fid,',%.17g',row);fprintf(fid,'\n');
                clear m fixed additive
            end
            fprintf('PASS %s %d %s, matched penalties and additive paths.\n',name,k,o.format);
        end
        clear D Q U
    end
end
end

function p=blocks(F,opt)
v=cellfun(@(f)mlpc_penalty(f,opt),F);
p=[sum(v(2:end-1)) sum(v([1 end]))];
end

function [g,l]=reduced(m,Z,b)
g=mv_first_order(Z,m.F,m.shape,repmat(m.F{end}(end,:),size(b,1),1));
l=mv_first_order(Z,m.F,m.shape,b);
end

function scores=evaluate(m,Y,g,l)
S=g+m.gain*l;
v=mlpc_metrics(Y,S,mlpc_decide(S,m.rule));
scores=[v.acc v.auc v.macro v.micro];
end

function err=verify_paths(m,Z,b,g,l)
% Check against intercept-only and one-active-view full contractions.
id=1:min(13,size(b,1));
W=cellfun(@(x)[zeros(numel(id),size(x,2)-1),ones(numel(id),1)],Z,'UniformOutput',false);
B=m.F{end}(end,:)+b(id,:);
R=(1-numel(Z))*mv_forward(W,m.F,m.shape,B);
for j=1:numel(Z)
    A=W;A{j}=Z{j}(id,:);R=R+mv_forward(A,m.F,m.shape,B);
end
err=norm(g(id,:)+l(id,:)-R,'fro');
assert(err<1e-9);
end
