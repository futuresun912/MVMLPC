// Fused compact Nyström views for frozen models. Keep only a tile of
// normalized inputs, scores against landmarks and two narrow projections.
#include "mex.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#ifdef HAVE_OCTAVE
#include <octave/lo-blas-proto.h>
using Index = F77_INT;
#else
#include "blas.h"
using Index = mwSignedIndex;
#endif

namespace {
using Size = std::size_t;
void multiply(Index n, Index d, Index w, double *x, double *b, double *z,
              bool transpose=false, Index stride=0) {
    if (!stride) stride=n;
    Index ld=transpose ? w : d;
    double alpha=transpose ? 2. : 1., zero=0.;
#ifdef HAVE_OCTAVE
    const char *op=transpose ? "T" : "N";
    F77_FUNC(dgemm,DGEMM)(F77_CONST_CHAR_ARG2("N",1), F77_CONST_CHAR_ARG2(op,1),
        n,w,d,alpha,x,stride,b,ld,zero,z,n F77_CHAR_ARG_LEN(1) F77_CHAR_ARG_LEN(1));
#else
    char normal='N', op=transpose ? 'T' : 'N';
    dgemm(&normal,&op,&n,&w,&d,&alpha,x,&stride,b,&ld,&zero,z,&n);
#endif
}

void require(bool valid) {
    if (!valid) mexErrMsgIdAndTxt("MV:project","Invalid compiled feature map.");
}
bool matrix(const mxArray *a) {
    return a && mxIsDouble(a) && !mxIsSparse(a) && !mxIsComplex(a) &&
           mxGetNumberOfDimensions(a)==2;
}
const mxArray *field(const mxArray *m,const char *key) {
    const mxArray *a=mxGetField(m,0,key);
    require(matrix(a));
    return a;
}
double *values(const mxArray *m,const char *key,Size rows,Size cols) {
    const mxArray *a=field(m,key);
    require(mxGetM(a)==rows && mxGetN(a)==cols);
    return mxGetPr(a);
}
double *workspace(Size rows,Size cols) {
    require(cols<=std::numeric_limits<Size>::max()/sizeof(double)/rows);
    return static_cast<double*>(mxMalloc(rows*cols*sizeof(double)));
}

mxArray *project(const mxArray *a,const mxArray *map,Size n,Size views) {
    require(map && mxIsStruct(map) && mxGetNumberOfElements(map)==1);
    const Size d=mxGetN(a);
    if (*values(map,"d",1,1)!=d || mxGetM(a)!=n)
        mexErrMsgIdAndTxt("MV:features","Incorrect frozen view dimensions.");
    const mxArray *r=field(map,"landmarks"), *w=field(map,"white");
    const Size k=mxGetN(r), l=mxGetM(r), t=mxGetN(w);
    require(l && k && t && mxGetM(w)==l &&
            std::max({d,k,l,t}) < static_cast<Size>(std::numeric_limits<Index>::max()));
    const mxArray *clip=mxGetField(map,0,"clip");
    require(clip && mxIsLogicalScalar(clip));
    const bool clipped=mxIsLogicalScalarTrue(clip);
    const bool projectInput=!mxIsEmpty(field(map,"proj"));
    const Size width=projectInput ? d : k;
    require(width<=d);
    double *proj=projectInput ? values(map,"proj",d,k) : nullptr;
    double *center=values(map,"center",1,width);
    const mxArray *scale=field(map,"scale");
    require(mxGetM(scale)==1 && (mxGetN(scale)==1 || mxGetN(scale)==width));
    const bool scalar=mxGetN(scale)==1;
    double *sd=mxGetPr(scale);
    const double rms=*values(map,"rms",1,1);
    double *norms=values(map,"norm2",l,1), *linear=values(map,"reduce",k,t);
    double *offset=values(map,"offset",1,t);
    const double *input=mxGetPr(a);
    // Include columns the frozen image transform no longer uses.
    const Size total=mxGetNumberOfElements(a);
    for (Size i=0;i<total;++i)
        if (!std::isfinite(input[i]))
            mexErrMsgIdAndTxt("MV:features","Nonfinite query value.");
    require(t+1<=std::numeric_limits<Size>::max()/sizeof(double)/n);
    mxArray *result=mxCreateDoubleMatrix(n,t+1,mxREAL);
    double *z=mxGetPr(result);
    const Size batch=std::min<Size>(n,256);
    double *u=workspace(batch,width), *b=projectInput ? workspace(batch,k) : u;
    double *kernel=workspace(batch,l), *norm=workspace(batch,1);
    double *part=workspace(batch,t), *lift=workspace(batch,t);
    const double factor=std::sqrt(static_cast<double>(views));
    for (Size base=0;base<n;base+=batch) {
        const Size count=std::min(n-base,batch);
        for (Size j=0;j<width;++j) {
            const double s=sd[scalar ? 0 : j];
            const double *x=input+base+n*j;
            double *col=u+count*j;
            for (Size i=0;i<count;++i) {
                double h=(x[i]-center[j])/s;
                col[i]=clipped ? std::min(5.,std::max(-5.,h)) : h;
            }
        }
        if (projectInput) multiply(count,d,k,u,proj,b);
        std::fill(norm,norm+count,0.);
        for (Size j=0;j<k;++j) {
            double *y=b+count*j;
            for (Size i=0;i<count;++i) {
                y[i]/=rms;
                norm[i]+=y[i]*y[i];
            }
        }
        // Overwrite twice-dot with the same one-exp kernel used by V4.
        multiply(count,k,l,b,mxGetPr(r),kernel,true);
#ifdef MV_BATCH
        radial(kernel,count,l,norm,norms,true);
#else
        for (Size j=0;j<l;++j) {
            double *col=kernel+count*j;
            for (Size i=0;i<count;++i) {
                const double dist=norm[i]+norms[j]-col[i];
                const double x=dist>0. ? std::exp(-.25*dist) : 1.;
                const double y=x*x;
                col[i]=.5*(y*y+x);
            }
        }
#endif
        multiply(count,k,t,b,linear,part);
        multiply(count,l,t,kernel,mxGetPr(w),lift);
        for (Size j=0;j<t;++j) {
            double *dst=z+n*j+base;
            for (Size i=0;i<count;++i) {
                const Size id=i+count*j;
                dst[i]=(std::sqrt(.30)*part[id]+std::sqrt(.70)*(lift[id]-offset[j]))/factor;
            }
        }
    }
    std::fill(z+n*t,z+n*(t+1),1.);
    mxFree(u);
    if (projectInput) mxFree(b);
    mxFree(kernel);mxFree(norm);mxFree(part);mxFree(lift);
    return result;
}

#ifndef MV_BATCH
mxArray *contract(const mxArray *Z, const mxArray *F, const mxArray *boundary, const mxArray *order) {
    require(mxIsCell(Z) && mxIsCell(F) && matrix(boundary) && !mxIsEmpty(boundary));
    const Size views=mxGetNumberOfElements(Z);
    require(views && mxGetNumberOfElements(F)==views+2 &&
            matrix(order) && mxGetNumberOfElements(order)==1);
    const double paths=mxGetScalar(order);
    require(paths==1. || paths==2.);
    const Size o=static_cast<Size>(paths), n=mxGetM(boundary);
    const Size limit=static_cast<Size>(std::numeric_limits<Index>::max());
    require(n<limit && mxGetN(boundary)%o==0);
    const Size batch=std::min<Size>(n,256);
    const mxArray *u=boundary;
    mxArray *next=nullptr;
    for (Size v=views;v>0;--v) {
        const mxArray *z=mxGetCell(Z,v-1), *f=mxGetCell(F,v);
        require(matrix(z) && matrix(f) && !mxIsEmpty(f) && mxGetM(z)==n &&
                mxGetN(z)==mxGetM(f) && mxGetN(z)<limit && mxGetN(f)<limit);
        const Size b=mxGetN(u)/o, width=mxGetN(f);
        require(width%b==0);
        const Size a=width/b;
        require(a<=std::numeric_limits<Size>::max()/sizeof(double)/o/n);
        mxArray *out=mxCreateDoubleMatrix(n,a*o,mxREAL);
        const double *prior=mxGetPr(u);
        double *result=mxGetPr(out), *T=workspace(batch,width);
        double *zData=mxGetPr(z), *weight=mxGetPr(f);
        for (Size base=0;base<n;base+=batch) {
            const Size rows=std::min(n-base,batch);
            multiply(rows,mxGetN(z),width,zData+base,weight,T,false,n);
            for (Size path=0;path<o;++path)
                for (Size col=0;col<a;++col) {
                    double *dst=result+base+n*(col+path*a);
                    for (Size j=0;j<b;++j) {
                        const double *x=T+rows*(col+j*a);
                        const double *h=prior+base+n*(j+path*b);
                        for (Size i=0;i<rows;++i) dst[i]+=x[i]*h[i];
                    }
                }
        }
        mxFree(T);
        if (next) mxDestroyArray(next);
        next=out;
        u=next;
    }
    return next;
}
#endif

mxArray *projectAll(const mxArray *const *in) {
    if (!mxIsCell(in[0]) || !mxIsCell(in[1]) ||
        mxIsEmpty(in[0]) || mxGetNumberOfDimensions(in[0])!=2 ||
        (mxGetM(in[0])!=1 && mxGetN(in[0])!=1) ||
        mxGetNumberOfElements(in[0])!=mxGetNumberOfElements(in[1]))
        mexErrMsgIdAndTxt("MV:views","Expected matching view and map cells.");
    const Size views=mxGetNumberOfElements(in[0]);
    mxArray *out=mxCreateCellMatrix(1,views);
    Size n=0;
    for (Size i=0;i<views;++i) {
        const mxArray *a=mxGetCell(in[0],i);
        if (!matrix(a) || mxIsEmpty(a))
            mexErrMsgIdAndTxt("MV:features","Expected real nonempty dense double views.");
        if (i==0) n=mxGetM(a);
        mxSetCell(out,i,project(a,mxGetCell(in[1],i),n,views));
    }
    return out;
}
}

#ifndef MV_BATCH
void mexFunction(int nlhs,mxArray **out,int nrhs,const mxArray **in) {
    if (nrhs==4 && nlhs==1) {
        // Second phase. Contract the estimated sample code after mv_codes.
        out[0]=contract(in[0],in[1],in[2],in[3]);
        return;
    }
    if (nlhs!=1 || nrhs!=2)
        mexErrMsgIdAndTxt("MV:views","Use Z=mv_tile_mex(views,maps) with matching cells.");
    out[0]=projectAll(in);
}
#endif
