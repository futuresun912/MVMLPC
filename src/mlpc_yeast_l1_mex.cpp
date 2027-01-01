// Optional exact row-wise Manhattan distances for the Yeast kernel map.
// Enable with build_yeast_mex. Do not enable fast-math.
// D = mlpc_yeast_l1_mex(A) computes D(A,A), exploiting symmetry.
// D = mlpc_yeast_l1_mex(A,B) computes D(A,B), including singleton queries.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "mex.h"
#include <algorithm>
#include <cmath>

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    if ((nrhs != 1 && nrhs != 2) || nlhs != 1)
        mexErrMsgIdAndTxt("MLPC:yeastL1", "Expected one or two inputs and one output.");
    for (int i = 0; i < nrhs; ++i) {
        const mxArray *x = prhs[i];
        if (!mxIsDouble(x) || mxIsComplex(x) || mxIsSparse(x) ||
            mxGetNumberOfDimensions(x) != 2 || mxGetN(x) != mxGetN(prhs[0]))
            mexErrMsgIdAndTxt("MLPC:yeastL1",
                "Expected dense real double matrices of matching width.");
    }
    const mwSize n = mxGetM(prhs[0]), m = mxGetM(prhs[nrhs - 1]);
    const mwSize d = mxGetN(prhs[0]);
    plhs[0] = mxCreateDoubleMatrix(n, m, mxREAL);
    if (!n || !m || !d) return;
    const double *a = mxGetPr(prhs[0]), *b = mxGetPr(prhs[nrhs - 1]);
    double *out = mxGetPr(plhs[0]);

    // Keep a block of rows in cache. Each pair accumulates coordinates in
    // the MATLAB loop order, allowing vectorization across independent rows.
    const mwSize tile = 128;
    for (mwSize first = 0; first < n; first += tile) {
        const mwSize last = std::min(first + tile, n);
        const mwSize bound = nrhs == 1 ? last : m;
        for (mwSize j = 0; j < bound; ++j) {
            const mwSize start = nrhs == 1 ? std::max(first, j) : first;
            double *col = out + j*n;
            for (mwSize k = 0; k < d; ++k) {
                const double *x = a + k*n;
                const double y = b[j + k*m];
                for (mwSize i = start; i < last; ++i)
                    col[i] += std::abs(x[i] - y);
            }
            if (nrhs == 1)
                for (mwSize i = std::max(first, j + 1); i < last; ++i)
                    out[j + i*n] = col[i];
        }
    }
}
