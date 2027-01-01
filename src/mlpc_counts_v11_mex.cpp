// Exact sufficient statistics for one ascending grid of label thresholds.
// Each (row,label) records the last threshold it passes. Suffix sums then
// recover all confusion counts without allocating n x L x grid tensors.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "mex.h"
#include <algorithm>
#include <cmath>

namespace {
void require(bool ok,const char *message) {
    if (!ok) mexErrMsgIdAndTxt("MLPC:counts","%s",message);
}
void matrix(const mxArray *a) {
    require(mxIsDouble(a) && !mxIsSparse(a) && !mxIsComplex(a) &&
            mxGetNumberOfDimensions(a)==2,"A real dense double matrix is required.");
}
void suffix(double *v,mwSize dim,mwSize bins) {
    for (mwSize b=bins-1;b>0;--b)
        for (mwIndex i=0;i<dim;++i) v[i+(b-1)*dim]+=v[i+b*dim];
}
}
void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]) {
    require(nrhs==4 && nlhs==4,"Use [N,T,P,U]=kernel(scores,truth,grid,force).");
    for (int j=0;j<3;++j) matrix(prhs[j]);
    const mwSize n=mxGetM(prhs[0]),l=mxGetN(prhs[0]),b=mxGetN(prhs[2]);
    require(n>0 && l>0 && b>0 && mxGetM(prhs[1])==n && mxGetN(prhs[1])==l &&
            mxGetM(prhs[2])==l,"Invalid dimensions.");
    require(mxIsLogicalScalar(prhs[3]) && !mxIsSparse(prhs[3]),"Logical scalar required.");
    const bool force=mxIsLogicalScalarTrue(prhs[3]);
    const double *s=mxGetPr(prhs[0]), *y=mxGetPr(prhs[1]), *grid=mxGetPr(prhs[2]);
    for (mwIndex j=0;j<l;++j)
        for (mwIndex a=0;a<b;++a)
            require(std::isfinite(grid[j+a*l]) && (!a || grid[j+a*l]>=grid[j+(a-1)*l]),
                    "Each row of the grid must be ascending and finite.");
    for (int h=0;h<4;++h) plhs[h]=mxCreateDoubleMatrix(h<2?n:l,b,mxREAL);
    double *N=mxGetPr(plhs[0]), *T=mxGetPr(plhs[1]), *P=mxGetPr(plhs[2]), *U=mxGetPr(plhs[3]);
    mwIndex *top=static_cast<mwIndex*>(mxCalloc(n,sizeof(mwIndex)));
    for (mwIndex j=0;j<l;++j) {
        for (mwIndex i=0;i<n;++i) {
            const mwIndex k=i+n*j;
            const double z=s[k],hit=y[k];
            require(std::isfinite(z) && (hit==0. || hit==1.),"Invalid scores or binary targets.");
            if (force && z>s[i+n*top[i]]) top[i]=j;
            if (z<grid[j]) continue;
            mwIndex lo=0, hi=b;
            while (hi-lo>1) {
                const mwIndex mid=lo+(hi-lo)/2;
                if (z>=grid[j+mid*l]) lo=mid; else hi=mid;
            }
            N[i+lo*n]+=1.; T[i+lo*n]+=hit;
            P[j+lo*l]+=1.; U[j+lo*l]+=hit;
        }
    }
    suffix(N,n,b); suffix(T,n,b); suffix(P,l,b); suffix(U,l,b);
    if (force) {
        // An empty row is filled from the largest RAW score. This can
        // differ from the label with the largest scaled margin.
        for (mwIndex a=0;a<b;++a)
            for (mwIndex i=0;i<n;++i) if (N[i+a*n]==0.) {
                const mwIndex j=top[i];const double hit=y[i+n*j];
                N[i+a*n]=1.;T[i+a*n]=hit;P[j+a*l]+=1.;U[j+a*l]+=hit;
            }
    }
    mxFree(top);
}
