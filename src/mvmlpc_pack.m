function p=mvmlpc_pack(m)
% Drop training rows only when the selected prediction path is independent
% of them. Parameter counts and nonzero counts still describe the full fit.
% Some feature maps such as Yeast PRESS retain separate training references.
p=m;
if isfield(m,'codeMap')||strcmp(m.opt.part,'global')
    p.F{end}=m.F{end}(end,:);
    p.X={};p.gram=[];
end
end
