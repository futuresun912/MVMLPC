// Divide-and-conquer eigenpairs for a real symmetric training Gram matrix.
// Calls the runtime's own LAPACK using its integer and Fortran ABI.
#include "mex.h"
#include <cmath>
#include <limits>
#include <cstddef>
#ifdef HAVE_OCTAVE
#include <octave/f77-fcn.h>
using Index = F77_INT;
extern "C" F77_RET_T F77_FUNC(dsyevd, DSYEVD)(
    F77_CONST_CHAR_ARG_DECL, F77_CONST_CHAR_ARG_DECL, const Index&, double*,
    const Index&, double*, double*, const Index&, Index*, const Index&,
    Index& F77_CHAR_ARG_LEN_DECL F77_CHAR_ARG_LEN_DECL);
#else
#include "lapack.h"
using Index = mwSignedIndex;
#endif

namespace {
Index solve(Index n, double *a, double *e, double *work, Index len,
            Index *iwork, Index ilen) {
    Index info=0;
#ifdef HAVE_OCTAVE
    F77_FUNC(dsyevd, DSYEVD)(F77_CONST_CHAR_ARG2("V",1), F77_CONST_CHAR_ARG2("U",1),
          n, a, n, e, work, len, iwork, ilen, info
          F77_CHAR_ARG_LEN(1) F77_CHAR_ARG_LEN(1));
#else
    char vec='V', upper='U';
    dsyevd(&vec, &upper, &n, a, &n, e, work, &len, iwork, &ilen, &info);
#endif
    return info;
}
}
void mexFunction(int nlhs, mxArray **out, int nrhs, const mxArray **in) {
    if (nrhs!=1 || nlhs!=2 || !mxIsDouble(in[0]) || mxIsSparse(in[0]) ||
        mxIsComplex(in[0]) || mxGetNumberOfDimensions(in[0])!=2 ||
        mxGetM(in[0])!=mxGetN(in[0]) || mxIsEmpty(in[0]))
        mexErrMsgIdAndTxt("MV:sym","Expected [U,e]=mv_sym_mex(G) with real dense square G.");
    const std::size_t width=mxGetM(in[0]);
    // Guard 2*n^2 + 6*n + 1 elements before LAPACK's workspace query.
    const double needed=2.*width*width+6.*width+1.;
    if (needed>=static_cast<double>(std::numeric_limits<Index>::max()))
        mexErrMsgIdAndTxt("MV:sym","Gram matrix exceeds the LAPACK integer range.");
    Index n=static_cast<Index>(width);
    const double *g=mxGetPr(in[0]);
    for (std::size_t i=0;i<width*width;++i)
        if (!std::isfinite(g[i])) mexErrMsgIdAndTxt("MV:sym","Expected a finite Gram matrix.");
    out[0]=mxDuplicateArray(in[0]);
    out[1]=mxCreateDoubleMatrix(n,1,mxREAL);
    double *a=mxGetPr(out[0]), *e=mxGetPr(out[1]);
    double query=0.;
    Index ilen=0;
    if (solve(n,a,e,&query,-1,&ilen,-1)!=0 || !(query>=1.) || ilen<1 ||
            query>=static_cast<double>(std::numeric_limits<Index>::max()))
        mexErrMsgIdAndTxt("MV:sym","Invalid LAPACK workspace size.");
    Index len=static_cast<Index>(query);
    double *work=static_cast<double*>(mxCalloc(len,sizeof(double)));
    Index *iwork=static_cast<Index*>(mxCalloc(ilen,sizeof(Index)));
    Index info=solve(n,a,e,work,len,iwork,ilen);
    mxFree(work);mxFree(iwork);
    if (info!=0) mexErrMsgIdAndTxt("MV:sym","LAPACK failed to compute eigenpairs.");
}
