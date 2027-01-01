// Modified Weiszfeld in the implicit Frobenius metric. Update projected
// points in parallel with raw coefficients to avoid an r-by-r multiply
// each iteration. O(k*r) scratch, reused across independent queries.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "mex.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
double squared(const double *x, mwSize r) {
    double s=0;
    for (mwIndex j=0; j<r; ++j) s+=x[j]*x[j];
    return s;
}
void require(bool ok) {
    if (!ok) mexErrMsgIdAndTxt("MVMLPC:weber",
        "Expected finite real matrices B, projected B, valid indices and nonnegative weights.");
}
}

void mexFunction(int nlhs, mxArray *out[], int nrhs, const mxArray *in[]) {
    require(nrhs==4 && nlhs==2);
    for (int j=0;j<4;++j) {
        require(mxIsDouble(in[j]) && !mxIsComplex(in[j]) &&
                !mxIsSparse(in[j]) && mxGetNumberOfDimensions(in[j])==2);
        const double *data=mxGetPr(in[j]);
        for (mwIndex i=0; i<mxGetNumberOfElements(in[j]); ++i)
            require(std::isfinite(data[i]));
    }
    const mwSize N=mxGetM(in[0]), r=mxGetN(in[0]), n=mxGetM(in[2]), k=mxGetN(in[2]);
    require(N && r && k && mxGetM(in[1])==N && mxGetN(in[1])==r &&
            mxGetM(in[3])==n && mxGetN(in[3])==k);
    const double *B=mxGetPr(in[0]), *P=mxGetPr(in[1]);
    const double *ids=mxGetPr(in[2]), *weights=mxGetPr(in[3]);
    for (mwIndex i=0;i<n*k;++i)
        require(ids[i]>=1 && ids[i]<=N && std::floor(ids[i])==ids[i] && weights[i]>=0);
    out[0]=mxCreateDoubleMatrix(n,r,mxREAL);
    out[1]=mxCreateDoubleMatrix(n,1,mxREAL);
    if (!n) return;
    require(k<=std::numeric_limits<mwSize>::max()/r);
    double *result=mxGetPr(out[0]), *steps=mxGetPr(out[1]);
    std::vector<double> points(k*r), projected(k*r), delta(r), a(k), w(k);
    std::vector<double> raw(r), center(r), force(r), target(r), mapped(r);
    for (mwIndex i=0; i<n; ++i) {
        double scale=std::numeric_limits<double>::min();
        std::fill(raw.begin(),raw.end(),0.);
        std::fill(center.begin(),center.end(),0.);
        bool active=false;
        for (mwIndex j=0; j<k; ++j) {
            const mwIndex row=static_cast<mwIndex>(ids[i+j*n])-1;
            w[j]=weights[i+j*n];
            active=active || w[j]>0;
            for (mwIndex h=0; h<r; ++h) {
                const double b=B[row+h*N], p=P[row+h*N];
                points[j*r+h]=b;
                projected[j*r+h]=p;
                raw[h]+=w[j]*b;
                center[h]+=w[j]*p;
            }
            scale=std::max(scale,std::sqrt(squared(&projected[j*r],r)));
        }
        if (!active) continue;
        double mass, sum, norm;
        auto optimal = [&](const double *x) {
            mass=0.; sum=0.;
            std::fill(force.begin(),force.end(),0.);
            for (mwIndex j=0; j<k; ++j) {
                for (mwIndex h=0;h<r;++h) delta[h]=projected[j*r+h]-x[h];
                const double d=std::sqrt(squared(delta.data(),r));
                if (d<=1e-12*scale) {
                    mass+=w[j];
                    a[j]=0.;
                    continue;
                }
                a[j]=w[j]/d;
                sum+=a[j];
                for (mwIndex h=0;h<r;++h) force[h]+=a[j]*delta[h];
            }
            norm=std::sqrt(squared(force.data(),r));
            return norm<=mass+1e-12;
        };
        // Check vertices first, in neighbor order, including coincident points.
        if (k<=10) {
            for (mwIndex j=0; j<k; ++j) {
                if (w[j]>0 && optimal(&projected[j*r])) {
                    std::copy_n(&points[j*r],r,raw.begin());
                    active=false;
                    break;
                }
            }
        }
        for (int it=1;active && it<=200;++it) {
            steps[i]=it;
            if (optimal(center.data())) break;
            std::fill(target.begin(),target.end(),0.);
            std::fill(mapped.begin(),mapped.end(),0.);
            for (mwIndex j=0;j<k;++j)
                for (mwIndex h=0;h<r;++h) {
                    target[h]+=a[j]*points[j*r+h];
                    mapped[h]+=a[j]*projected[j*r+h];
                }
            const double fraction=1.-mass/norm;
            for (mwIndex h=0;h<r;++h) {
                raw[h]+=fraction*(target[h]/sum-raw[h]);
                delta[h]=fraction*(mapped[h]/sum-center[h]);
                center[h]+=delta[h];
            }
            if (std::sqrt(squared(delta.data(),r))<=1e-10*scale) break;
        }
        for (mwIndex h=0;h<r;++h) result[i+h*n]=raw[h];
    }
}
