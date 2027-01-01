function [o,arms]=kais_config(name,multi,split)
% Fixed in advance. None of the benchmark targets are loaded by the fit.
o=mv_options(struct('seed',41100+split,'maxIter',9));
arms={'TT','TR','CP'};
if strcmp(name,'yeast'),o.mode='press';end
if any(strcmp(name,{'mirflickr','pascal07'}))
    o.mode='image';o.maxIter=4;
end
if any(strcmp(name,{'rcv1s2','yahoo8'})),o.maxIter=5;end
if (multi && any(strcmp(name,{'scene','mirflickr','pascal07'})))||...
        (~multi && any(strcmp(name,{'birds','emotions','genbase'})))
    arms=[arms,{'p21','p12','p11','global','local','ridge'}];
end
end
