// Stable top k for small k. Scan the column-major query-by-train array once.
// The sorted answer itself is the only additional storage.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "mex.h"
#include <algorithm>
#include <cmath>
#include <limits>

void mexFunction(int nlhs, mxArray *out[], int nrhs, const mxArray *in[]) {
    if (nlhs!=2 || nrhs!=2 || !mxIsDouble(in[0]) || mxIsComplex(in[0]) ||
        mxIsSparse(in[0]) || mxGetNumberOfDimensions(in[0])!=2 ||
        !mxIsDouble(in[1]) || mxIsComplex(in[1]) || mxIsSparse(in[1]) ||
        mxGetNumberOfElements(in[1])!=1)
        mexErrMsgIdAndTxt("MVMLPC:topk","Use [ids,values]=mv_topk_mex(denseScores,k).");
    const mwSize n=mxGetM(in[0]), N=mxGetN(in[0]);
    const double count=mxGetScalar(in[1]);
    if (!(count>=1 && count<=N && count<=32 && count==std::floor(count)))
        mexErrMsgIdAndTxt("MVMLPC:topk","Expected integer 1 <= k <= min(32,N).");
    const mwSize k=static_cast<mwSize>(count);
    out[0]=mxCreateDoubleMatrix(n,k,mxREAL);
    out[1]=mxCreateDoubleMatrix(n,k,mxREAL);
    if (!n) return;
    double *idx=mxGetPr(out[0]), *value=mxGetPr(out[1]);
    const double *scores=mxGetPr(in[0]);
    std::fill(value,value+n*k,-std::numeric_limits<double>::infinity());
    for (mwIndex j=0; j<N; ++j) {
        for (mwIndex i=0; i<n; ++i) {
            const double z=scores[i+n*j];
            if (!std::isfinite(z))
                mexErrMsgIdAndTxt("MVMLPC:topk","Scores must be finite.");
            mwIndex pos=i+(k-1)*n;
            if (z<=value[pos]) continue;
            while (pos>=n && z>value[pos-n]) {
                value[pos]=value[pos-n];
                idx[pos]=idx[pos-n];
                pos-=n;
            }
            value[pos]=z;
            idx[pos]=static_cast<double>(j+1);
        }
    }
}
