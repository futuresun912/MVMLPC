// Optional CPU proximal operator of a_i * ||row_i||_1^2.
// Process 32 adjacent rows at a time, with one output-sized temporary
// (the output itself). No dense threshold, active mask or sorted copy.
#include "mex.h"
#include <cmath>
#include <algorithm>
#include <cstddef>

namespace {
using index_t = std::size_t;
constexpr index_t tile = 32;
void require(bool ok, const char *message) {
    if (!ok) mexErrMsgIdAndTxt("MLPC:proxV8", "%s", message);
}
}
void mexFunction(int nlhs, mxArray **out, int nrhs, const mxArray **in) {
    require(nlhs==1 && nrhs==2,"U = mlpc_prox_v8_mex(V, stepLambda)");
    for (int j=0;j<2;++j)
        require(mxIsDouble(in[j]) && !mxIsComplex(in[j]) && !mxIsSparse(in[j])
                && mxGetNumberOfDimensions(in[j])==2,"Use real, dense double matrices.");
    const index_t n=mxGetM(in[0]), d=mxGetN(in[0]), count=mxGetNumberOfElements(in[1]);
    require(count==1 || (mxGetM(in[1])==n && mxGetN(in[1])==1),
            "Expected a scalar or one nonnegative weight per row.");
    const double *v=mxGetPr(in[0]), *a=mxGetPr(in[1]);
    for (index_t i=0;i<count;++i)
        require(std::isfinite(a[i]) && a[i]>=0, "Invalid penalty scale.");
    out[0]=mxCreateDoubleMatrix(n,d,mxREAL);
    if (!n || !d) return;
    double *u=mxGetPr(out[0]);
    for (index_t first=0;first<n;first+=tile) {
        const index_t len=std::min(tile,n-first);
        double t[tile]={}, c[tile]={};
        for (index_t i=0;i<len;++i) c[i]=2*a[count==1 ? 0 : first+i];
        // With t=0, zeros are already excluded. The threshold increases
        // until the active set is unchanged. At most d deletions per row.
        for (index_t it=0;it<=d;++it) {
            double sum[tile]={}; index_t active[tile]={};
            for (index_t j=0;j<d;++j) {
                const double *col=v+j*n+first;
                for (index_t i=0;i<len;++i) {
                    const double x=std::abs(col[i]);
                    if (it==0 && !std::isfinite(x))
                        mexErrMsgIdAndTxt("MLPC:proxV8","Nonfinite coefficient.");
                    if (x>t[i]) {sum[i]+=x; ++active[i];}
                }
            }
            bool stable=true;
            for (index_t i=0;i<len;++i) {
                const double next=(c[i]/(1+c[i]*active[i]))*sum[i];
                require(std::isfinite(next),"Threshold overflow.");
                if (next!=t[i]) stable=false;
                t[i]=next;
            }
            if (stable) break;
        }
        for (index_t j=0;j<d;++j) {
            const index_t base=j*n+first;
            for (index_t i=0;i<len;++i) {
                const double x=v[base+i], y=std::abs(x)-t[i];
                u[base+i]=y>0 ? std::copysign(y,x) : 0;
            }
        }
    }
}
