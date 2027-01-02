// Evaluate the two-bandwidth Nystrom kernel without allocating distance
// and exponential matrices. The dot product is supplied by MATLAB's BLAS.
#include "mex.h"
#include <cmath>
#include <cstddef>

void mexFunction(int nlhs, mxArray **out, int nrhs, const mxArray **in) {
    if (nrhs != 3 || nlhs != 1)
        mexErrMsgIdAndTxt("MV:rbf","Use K=mv_rbf_mex(qnorm2,rnorm2,twiceDot).");
    for (int i=0; i<3; ++i) {
        if (!mxIsDouble(in[i]) || mxIsSparse(in[i]) || mxIsComplex(in[i])
                || mxIsEmpty(in[i]) || mxGetNumberOfDimensions(in[i])!=2)
            mexErrMsgIdAndTxt("MV:rbf","Expected three real dense double matrices.");
    }
    const std::size_t n=mxGetM(in[2]), m=mxGetN(in[2]);
    if (mxGetM(in[0])!=n || mxGetN(in[0])!=1 ||
        mxGetM(in[1])!=m || mxGetN(in[1])!=1)
        mexErrMsgIdAndTxt("MV:rbf","Squared norms must be aligned column vectors.");
    const double *q=mxGetPr(in[0]), *r=mxGetPr(in[1]), *dot=mxGetPr(in[2]);
    out[0]=mxCreateDoubleMatrix(n,m,mxREAL);
    double *K=mxGetPr(out[0]);
    for (std::size_t j=0; j<m; ++j) {
        for (std::size_t i=0; i<n; ++i) {
            const double delta=q[i]+r[j]-dot[j*n+i];
            const double d=delta>0. ? delta : 0.;
            K[j*n+i]=.5*(std::exp(-d)+std::exp(-.25*d));
        }
    }
}
