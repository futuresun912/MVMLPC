function h=mv_right(T,b,o)
n=size(b,1);
if o<=2 && numel(T)>4096 && exist('mv_chain_mex','file')==3
    h=mv_chain_mex(T,b,false);return
end
h=reshape(sum(bsxfun(@times,T,reshape(b,n,1,size(T,3),o)),3),n,[]);
end
