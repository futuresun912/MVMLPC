// Batch the fused dense view map and hybrid PRESS code transfer.
// Reuse the original projection layout, dimension checks and BLAS ABI.
#include <cmath>
#include <cstddef>
#include <cstring>
#include <algorithm>

namespace {
// GNU/Linux x86-64 has a vector exp in the system math library. Dispatch
// only on CPUs advertising AVX2. Other systems use the scalar implementation.
// No fast-math flags. Near exact ties mvmlpc_infer(...,true) remains available.
#if defined(__GLIBC__) && defined(__x86_64__) && defined(__GNUC__) && !defined(MV_SCALAR_EXP)
#if __GLIBC_PREREQ(2,22)
#define MV_VECTOR_EXP
using Vec = double __attribute__((vector_size(32)));
extern "C" Vec _ZGVdN4v_exp(Vec);
__attribute__((target("avx2")))
void radial4(double *dot,std::size_t n,std::size_t m,const double *x,const double *y,bool two) {
    const Vec zero={}, half={.5,.5,.5,.5};
    const double c=two ? -.25 : -1.;
    for (std::size_t j=0;j<m;++j) {
        const Vec yy={y[j],y[j],y[j],y[j]};
        for (std::size_t i=0;i+4<=n;i+=4) {
            Vec a,b;
            std::memcpy(&a,x+i,sizeof(a));
            std::memcpy(&b,dot+n*j+i,sizeof(b));
            const Vec d=(a+yy)-b;
            Vec v=_ZGVdN4v_exp((d>zero ? d : zero)*c);
            if (two) {
                const Vec z=v*v;
                v=half*(z*z+v);
            }
            std::memcpy(dot+n*j+i,&v,sizeof(v));
        }
    }
}
#endif
#endif

void radial(double *dot,std::size_t n,std::size_t m,const double *x,const double *y,bool two) {
    std::size_t first=0;
#ifdef MV_VECTOR_EXP
    if (__builtin_cpu_supports("avx2") && n>=4) {
        radial4(dot,n,m,x,y,two);
        first=n-n%4;
    }
#endif
    for (std::size_t j=0;j<m;++j) {
        for (std::size_t i=first;i<n;++i) {
            const double d=x[i]+y[j]-dot[n*j+i];
            const double v=d>0. ? std::exp((two ? -.25 : -1.)*d) : 1.;
            const double z=v*v;
            dot[n*j+i]=two ? .5*(z*z+v) : v;
        }
    }
}
}

#define MV_BATCH
#include "mv_tile_mex.cpp"

namespace {
mxArray *boundary(const mxArray *Z,const mxArray *code,const mxArray *gain,
                  const mxArray *base) {
    require(mxIsStruct(code) && mxGetNumberOfElements(code)==1 &&
            matrix(gain) && mxGetNumberOfElements(gain)==1 &&
            matrix(base) && mxGetM(base)==1 && mxGetN(base)>0);
    const mxArray *response=mxGetField(code,0,"response");
    require(response && mxIsStruct(response) && mxGetNumberOfElements(response)==1);
    const mxArray *flag=mxGetField(response,0,"hybrid");
    require(flag && mxIsLogicalScalarTrue(flag));
    const mxArray *anchors=field(response,"anchors");
    const Size k=mxGetN(anchors), m=mxGetM(anchors), r=mxGetN(base);
    const Size n=mxGetM(mxGetCell(Z,0)), views=mxGetNumberOfElements(Z);
    const Size limit=std::min<Size>(std::numeric_limits<Index>::max(),
                                    std::numeric_limits<Size>::max()/sizeof(double));
    require(k && m && m<limit && k<(limit-m)/3 && r<limit && n<=limit/r);
    Size width=0;
    for (Size j=0;j<views;++j) {
        const Size add=mxGetN(mxGetCell(Z,j))-1;
        require(add<limit-width);
        width+=add;
    }
    const Size d=3*k+m;
    double *projection=values(response,"projection",width,k);
    const double *center=values(response,"center",1,k);
    const double scale=*values(response,"scale",1,1);
    require(scale>0. && std::isfinite(scale));
    double *weights=values(code,"W",d,r);
    const double *bias=values(code,"bias",1,r), *prior=mxGetPr(base);
    const double factor=mxGetScalar(gain);
    double *q=mxGetPr(anchors);
    const Size tile=std::min<Size>(256,n);
    double *concat=workspace(tile,width), *features=workspace(tile,d);
    double *norm=workspace(tile,1), *qnorm=workspace(m,1), *delta=workspace(tile,r);
    std::fill(qnorm,qnorm+m,0.);
    for (Size j=0;j<k;++j)
        for (Size i=0;i<m;++i) qnorm[i]+=q[i+j*m]*q[i+j*m];
    mxArray *out=mxCreateDoubleMatrix(n,r,mxREAL);
    double *result=mxGetPr(out);
    for (Size lo=0;lo<n;lo+=tile) {
        const Size rows=std::min(n-lo,tile);
        double *col=concat;
        for (Size j=0;j<views;++j) {
            const mxArray *z=mxGetCell(Z,j);
            const double *a=mxGetPr(z);
            for (Size b=0;b+1<mxGetN(z);++b) {
                std::memcpy(col,a+n*b+lo,sizeof(double)*rows);
                col+=rows;
            }
        }
        multiply(rows,width,k,concat,projection,features);
        std::fill(norm,norm+rows,0.);
        for (Size j=0;j<k;++j) {
            double *u=features+j*rows;
            for (Size i=0;i<rows;++i) {
                const double x=(u[i]-center[j])/scale;
                u[i]=x;
                u[i+k*rows]=std::abs(x);
                u[i+2*k*rows]=x*x;
                norm[i]+=x*x;
            }
        }
        double *rbf=features+3*k*rows;
        multiply(rows,k,m,features,q,rbf,true);
        radial(rbf,rows,m,norm,qnorm,false);
        multiply(rows,d,r,features,weights,delta);
        for (Size j=0;j<r;++j)
            for (Size i=0;i<rows;++i)
                result[lo+i+n*j]=prior[j]+factor*(delta[i+j*rows]+bias[j]);
    }
    mxFree(concat);mxFree(features);mxFree(norm);mxFree(qnorm);mxFree(delta);
    return out;
}
}

void mexFunction(int nlhs,mxArray **out,int nrhs,const mxArray **in) {
    if (nlhs!=2 || nrhs!=5)
        mexErrMsgIdAndTxt("MV:batch","Use [Z,u]=mv_batch_mex(Q,maps,code,gain,base).");
    out[0]=projectAll(in);
    out[1]=boundary(out[0],in[2],in[3],in[4]);
}
