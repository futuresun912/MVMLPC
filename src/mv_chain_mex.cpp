// Batched row contractions for TT and TR in column-major layout.
// Arguments: T[n,a,b], H[n,b*o] (or n,a*o), transpose flag.
// Never materialize elementwise products of size n*a*b*o.
#include "mex.h"
#include <algorithm>
#include <cstddef>
void mexFunction(int nlhs,mxArray** out,int nrhs,const mxArray** in) {
    if(nrhs!=3 || nlhs!=1 || !mxIsLogicalScalar(in[2]))
        mexErrMsgIdAndTxt("MV:chain","Use Z=mv_chain_mex(T,H,transpose).");
    for(int k=0;k<2;k++) {
        if(!mxIsDouble(in[k]) || mxIsComplex(in[k]) || mxIsSparse(in[k])
                || mxIsEmpty(in[k]) || mxGetNumberOfDimensions(in[k])>3-k)
            mexErrMsgIdAndTxt("MV:chain","Use nonempty real dense double arrays.");
    }
    const bool tr=mxIsLogicalScalarTrue(in[2]);
    const mwSize* d=mxGetDimensions(in[0]);
    using size_type=std::size_t;
    const size_type n=d[0],a=d[1],b=mxGetNumberOfDimensions(in[0])>2?d[2]:1;
    const size_type p=tr?a:b,q=tr?b:a;
    if(mxGetM(in[1])!=n || mxGetN(in[1])%p!=0)
        mexErrMsgIdAndTxt("MV:chain","Rank or row count mismatch.");
    const size_type o=mxGetN(in[1])/p;
    if(o>2) mexErrMsgIdAndTxt("MV:chain","Only one or two boundary paths are supported.");
    out[0]=mxCreateDoubleMatrix(n,q*o,mxREAL);
    const double *x=mxGetPr(in[0]), *h=mxGetPr(in[1]);
    double *z=mxGetPr(out[0]);
    for(size_type u=0;u<o;u++)
        for(size_type col=0;col<q;col++) {
            double *dst=z+n*(col+u*q);
            for(size_type j=0;j<p;j++){
                const double *v=x+n*(tr?j+a*col:col+a*j);
                const double *w=h+n*(j+u*p);
                for(size_type i=0;i<n;i++) dst[i]+=v[i]*w[i];
            }
        }
}
