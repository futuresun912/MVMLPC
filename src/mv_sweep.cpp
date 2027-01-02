// Prefix contractions and per-sample outer products for fastSweep.
// mv_sweep(T,D,k,o,tr) applies T(1:k) to D in the indicated direction.
// o=0 for CP, 1 for TT, 2 for TR. mv_sweep(H,D,o) forms the gradient
// contribution for one projected core. Its last dimension sums paths.
#ifdef MV_OCTAVE
#include <octave/oct.h>
#else
#include "mex.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
using Size=std::size_t;
void check(bool ok) {
    if (ok) return;
#ifdef MV_OCTAVE
    error("mv_sweep: incompatible arguments or dimensions");
#else
    mexErrMsgIdAndTxt("MV:sweep","Incompatible arguments or dimensions.");
#endif
}
struct View {
    const double *data; Size n,a,b;
#ifdef MV_OCTAVE
    NDArray owner; // Keep converted scalars, ranges and diagonals alive.
#endif
};
#ifdef MV_OCTAVE
using Input=octave_value;
using Output=Matrix;
using Values=const octave_value *;
using Cells=Cell;
Cells cells(const Input& x) { check(x.iscell()); return x.cell_value(); }
Input item(const Cells& c,Size k) { return c(k); }
Size count(const Cells& c) { return c.numel(); }
double *pointer(Output& m) { return m.fortran_vec(); }
Size integer(const Input& x,Size limit) {
    check(x.is_real_scalar()); const double y=x.double_value();
    check(y>=0 && y<=limit && y==std::floor(y)); return static_cast<Size>(y);
}
View view(const Input& x) {
    check(x.is_double_type() && x.isreal() && !x.issparse() && !x.isempty() && x.ndims()<=3);
    const auto d=x.dims();
    const NDArray a=x.array_value();
    return {a.data(),Size(d(0)),Size(d(1)),x.ndims()==3?Size(d(2)):1,a};
}
Output output(Size n,Size w) { return Matrix(n,w); }
#else
using Input=const mxArray *;
using Output=mxArray *;
using Values=const mxArray **;
using Cells=Input;
Cells cells(Input x) { check(mxIsCell(x)); return x; }
Input item(Cells c,Size k) { return mxGetCell(c,k); }
Size count(Cells c) { return mxGetNumberOfElements(c); }
double *pointer(Output& m) { return mxGetPr(m); }
Size integer(Input x,Size limit) {
    check(mxIsDouble(x) && !mxIsComplex(x) && mxGetNumberOfElements(x)==1);
    const double y=mxGetScalar(x);
    check(y>=0 && y<=limit && y==std::floor(y)); return static_cast<Size>(y);
}
View view(Input x) {
    check(x && mxIsDouble(x) && !mxIsComplex(x) && !mxIsSparse(x) &&
          !mxIsEmpty(x) && mxGetNumberOfDimensions(x)<=3);
    const auto d=mxGetDimensions(x);
    return {mxGetPr(x),Size(d[0]),Size(d[1]),mxGetNumberOfDimensions(x)==3?Size(d[2]):1};
}
Output output(Size n,Size w) { return mxCreateDoubleMatrix(n,w,mxREAL); }
#endif

// This output tile never aliases the input boundary or the projected
// core. Fuse the two TR paths while each coefficient is in a register.
// The inner loop runs over independent rows, preserving the reduction
// order across i. GNU Octave builds disable fused multiply-add.
#if defined(MV_OCTAVE) && defined(__GLIBC__) && defined(__x86_64__) && \
    defined(__GNUC__) && __GNUC__>=7 && !defined(__clang__)
__attribute__((target_clones("avx2","default")))
#endif
void contract(double * __restrict y, Size ld, const double *x, Size stride,
              const double *t, Size n, Size rows, Size p, Size q, bool tr, Size o) {
    for(Size col=0;col<q;++col) {
        double *w=y+col*ld;
        std::fill_n(w,rows,0.);
        if(o==2) std::fill_n(w+q*ld,rows,0.);
        for(Size i=0;i<p;++i) {
            const double *v=t+n*(tr?i+p*col:col+q*i);
            const double *u=x+stride*i;
            if(o==2) {
                for(Size a=0;a<rows;++a) {
                    w[a]+=v[a]*u[a];
                    w[q*ld+a]+=v[a]*u[p*stride+a];
                }
            } else {
                for(Size a=0;a<rows;++a) w[a]+=v[a]*u[a];
            }
        }
    }
}

Output outer(View h,View d,Size paths) {
    check(paths && h.n==d.n && h.b==1 && d.b==1 && !(h.a%paths) && !(d.a%paths));
    const Size a=d.a/paths,b=h.a/paths,n=d.n;
    check(a<=std::numeric_limits<Size>::max()/sizeof(double)/n/b);
    Output result=output(n,a*b);
    double *z=pointer(result);
    for(Size j=0;j<b;++j)
        for(Size i=0;i<a;++i){
            const double *u=d.data+i*n,*v=h.data+j*n;
            double *w=z+n*(i+j*a);
            if(paths==1){
                for(Size k=0;k<n;++k) w[k]=u[k]*v[k];
            } else {
                for(Size k=0;k<n;++k) w[k]=u[k]*v[k]+u[k+a*n]*v[k+b*n];
            }
        }
    return result;
}

Output sweep(const Values& args,int nargs) {
    check(nargs==3 || nargs==5);
    const View d=view(args[1]);
    if(nargs==3) return outer(view(args[0]),d,integer(args[2],2));
    check(d.b==1);
    const auto ts=cells(args[0]);
    const Size k=integer(args[2],count(ts)),o=integer(args[3],2),n=d.n;
    const bool tr=integer(args[4],1)!=0;
    check(k && (!o || d.a%o==0));
    std::vector<View> cores;
    Size width=d.a,largest=d.a;
    for(Size j=0;j<k;++j) {
        View t=view(item(ts,tr?j:k-j-1));
        check(t.n==n);
        if(o){
            check((tr?t.a:t.b)==width/o);
            width=(tr?t.b:t.a)*o;
            largest=std::max(largest,width);
        } else check(t.a==width && t.b==1);
        cores.push_back(t);
    }
    check(largest<=std::numeric_limits<Size>::max()/sizeof(double)/n);
    Output result=output(n,width);
    double *z=pointer(result);
    const Size tile=std::min<Size>(n,256);
    if(!o){
        for(Size first=0;first<n*width;first+=tile){
            const Size len=std::min(tile,n*width-first);
            for(Size i=first;i<first+len;++i) z[i]=cores[0].data[i]*d.data[i];
            for(Size j=1;j<k;++j)
                for(Size i=first;i<first+len;++i) z[i]*=cores[j].data[i];
        }
        return result;
    }
    std::vector<double> tmp(tile*largest),other(tile*largest);
    for(Size first=0;first<n;first+=tile){
        const Size rows=std::min(n-first,tile);
        const double *x=d.data+first;
        Size stride=n;
        for(Size j=0;j<k;++j){
            const View& t=cores[j];
            const Size p=tr?t.a:t.b,q=tr?t.b:t.a;
            double *y=(j+1==k)?z+first:(j%2?other.data():tmp.data());
            const Size ld=j+1==k?n:tile;
            contract(y,ld,x,stride,t.data+first,n,rows,p,q,tr,o);
            x=y;stride=ld;
        }
    }
    return result;
}
}
#ifdef MV_OCTAVE
DEFUN_DLD(mv_sweep,args,nargout,"Batched core contractions for fastSweep.") {
    check(nargout==1);
    return ovl(sweep(args.array_value().data(),args.length()));
}
#else
void mexFunction(int nlhs,mxArray **out,int nrhs,const mxArray **in) {
    check(nlhs==1);
    out[0]=sweep(in,nrhs);
}
#endif
