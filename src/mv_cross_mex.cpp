// Dense query-by-training product of sparse rows. A final bias feature can
// make the result dense even for very sparse inputs. Write the dense block
// directly in ascending feature order, avoiding a sparse output and sort.
#include "mex.h"

void mexFunction(int nlhs,mxArray *out[],int nrhs,const mxArray *in[]) {
    if (nlhs!=1 || nrhs!=2)
        mexErrMsgIdAndTxt("MVMLPC:cross","Use S=mv_cross_mex(sparseQ,sparseX).");
    for (int j=0;j<2;++j)
        if (!mxIsDouble(in[j]) || !mxIsSparse(in[j]) || mxIsComplex(in[j]))
            mexErrMsgIdAndTxt("MVMLPC:cross","Two real sparse double matrices are required.");
    const mwSize n=mxGetM(in[0]), N=mxGetM(in[1]), d=mxGetN(in[0]);
    if (d!=mxGetN(in[1]))
        mexErrMsgIdAndTxt("MVMLPC:cross","Feature counts must agree.");
    out[0]=mxCreateDoubleMatrix(n,N,mxREAL);
    if (!n||!N) return;
    double *S=mxGetPr(out[0]);
    const double *q=mxGetPr(in[0]), *x=mxGetPr(in[1]);
    const mwIndex *qi=mxGetIr(in[0]), *qj=mxGetJc(in[0]);
    const mwIndex *xi=mxGetIr(in[1]), *xj=mxGetJc(in[1]);
    for (mwIndex h=0;h<d;++h) {
        if (qj[h]==qj[h+1]) continue;
        for (mwIndex p=xj[h];p<xj[h+1];++p) {
            double *col=S+n*xi[p];
            const double scale=x[p];
            for (mwIndex t=qj[h];t<qj[h+1];++t)
                col[qi[t]]+=q[t]*scale;
        }
    }
}
