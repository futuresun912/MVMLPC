// Fuse the cosine denominator, normalization and product of one view.
// Do not reorder divisions or clip individual cosines before top-k.
#include "mex.h"
#include <cstddef>

void mexFunction(int nlhs, mxArray **out, int nrhs, const mxArray **in) {
    if (nrhs != 4 || nlhs != 1)
        mexErrMsgIdAndTxt("MV:cos","Use Y=mv_cosine_mex(S,dotBlock,qn,xn).");
    for (int i=0; i<4; ++i) {
        if (!mxIsDouble(in[i]) || mxIsSparse(in[i]) || mxIsComplex(in[i])
                || mxIsEmpty(in[i]) || mxGetNumberOfDimensions(in[i])!=2)
            mexErrMsgIdAndTxt("MV:cos","Expected four real dense double matrices.");
    }
    const std::size_t n=mxGetM(in[0]), m=mxGetN(in[0]);
    if (mxGetM(in[1])!=n || mxGetN(in[1])!=m ||
        mxGetM(in[2])!=n || mxGetN(in[2])!=1 ||
        mxGetM(in[3])!=1 || mxGetN(in[3])!=m)
        mexErrMsgIdAndTxt("MV:cos","Use matching scores, dots, column and row norms.");
    const double *s=mxGetPr(in[0]), *dot=mxGetPr(in[1]);
    const double *q=mxGetPr(in[2]), *x=mxGetPr(in[3]);
    out[0]=mxCreateDoubleMatrix(n,m,mxREAL);
    double *y=mxGetPr(out[0]);
    const double inf=mxGetInf();
    for (std::size_t j=0; j<m; ++j) {
        for (std::size_t i=0; i<n; ++i) {
            const double den=q[i]*x[j];
            y[j*n+i]=s[j*n+i]*(dot[j*n+i]/(den==0 ? inf : den));
        }
    }
}
