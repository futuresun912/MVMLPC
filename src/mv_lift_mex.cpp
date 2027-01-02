// Evaluate a two-bandwidth RBF map using exp(-d/4) and its fourth power.
// Inputs are scaled queries, stored squared landmark norms and 2*Q*R'.
// Only the norm and elementwise operations run here. Keep GEMM in BLAS.
#include "mex.h"
#include <cstddef>
#include <cmath>
#include <vector>

void mexFunction(int nlhs,mxArray **out,int nrhs,const mxArray **in) {
    if(nlhs!=1 || nrhs!=3)
        mexErrMsgIdAndTxt("MV:lift","Use K=mv_lift_mex(Q,norm2,twiceDot).");
    for(int k=0;k<3;++k) {
        if(!mxIsDouble(in[k]) || mxIsSparse(in[k]) || mxIsComplex(in[k]) ||
           mxIsEmpty(in[k]) || mxGetNumberOfDimensions(in[k])!=2)
            mexErrMsgIdAndTxt("MV:lift","Expected real dense matrices of doubles.");
    }
    const std::size_t n=mxGetM(in[2]),m=mxGetN(in[2]),d=mxGetN(in[0]);
    if(mxGetM(in[0])!=n || mxGetM(in[1])!=m || mxGetN(in[1])!=1)
        mexErrMsgIdAndTxt("MV:lift","Incompatible query and landmark dimensions.");
    const double *q=mxGetPr(in[0]),*norm2=mxGetPr(in[1]),*dot=mxGetPr(in[2]);
    out[0]=mxCreateDoubleMatrix(n,m,mxREAL);
    double *K=mxGetPr(out[0]);
    std::vector<double> a(n,0.);
    for(std::size_t col=0;col<d;++col) {
        const double *x=q+n*col;
        for(std::size_t i=0;i<n;++i) a[i]+=x[i]*x[i];
    }
    for(std::size_t j=0;j<m;++j) {
        for(std::size_t i=0;i<n;++i) {
            const double dist=a[i]+norm2[j]-dot[n*j+i];
            const double x=dist>0 ? std::exp(-.25*dist) : 1.;
            const double y=x*x;
            K[n*j+i]=.5*(y*y+x);
        }
    }
}
