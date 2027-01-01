function f=mlpc_penalty(Z,o)
% One row per group. The exclusive penalty uses ||z||_{pq/(p+q)}^p.
if strcmp(o.penalty,'ridge')
    f=sum(Z(:).^2);
elseif o.p==2 && o.q==2
    f=sum(sum(abs(Z),2).^2);
else
    s=o.p*o.q/(o.p+o.q);
    f=sum(sum(abs(Z).^s,2).^(o.p/s));
end
end
