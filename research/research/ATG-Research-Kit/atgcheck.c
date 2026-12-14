/* atgcheck.c -- one-sided checker for the three contraction orders in the paper.
   C11.  Floating point proposes a rectangle and branch weights.  All tests
   that can return EXCLUDED use integer bounds.  See README.md for the model. */
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>

typedef int64_t I;
typedef uint64_t U;
enum { F=20, S=1<<F, P=1<<28 };
typedef struct { I n,d,r,t,h,b,q,e; } Problem;
typedef struct { I x,y,o,l,k; } Shape; /* width, half height, hub, left & right centers */
typedef struct { I W, A[3], chi, delta, alpha, beta, entropy, gap, margin, p[3]; } Bound;
static I up(I a,I b) { return a/b+(a%b!=0); } /* a>=0,b>0 */
static I minI(I a,I b) {return a<b?a:b;}
static I maxI(I a,I b) {return a>b?a:b;}
static I downprod(I a,I b) {return (a*b)/S;}
static I upprod(I a,I b) {return up(a*b,S);}

/* Bound S*log2(v) from below or above, 1<=v<=2^30.
   Start with an exact normalized mantissa in [1,2). Square it, extracting
   a bit, then round the normalized mantissa in the requested direction.
   mantissa = 2 is handled before squaring. Its log residual is one. */
static I logbound(I v,int upper) {
    I n=0;
    U m=(U)v,unit=UINT64_C(1)<<31;
    while (m<unit) {m<<=1; n++;}
    I w=(31-n)*S;
    for (I b=S/2;b>0;b>>=1) {
        if(m==2*unit) return w+2*b;
        U a=m*m,div=unit;
        if(a>=2*unit*unit) {w+=b;div=2*unit;}
        m=a/div+(upper && a%div!=0);
    }
    return w+(upper && m>unit);
}
static I lo(I v) {return logbound(v,0);}
static I hi(I v) {return logbound(v,1);}
/* v=x^2+y^2 <= 2*1000^2.  The scaled radicand is below 2^61. */
static I dist(I x,I y,int upper) {
    I v=(x*x+y*y)*S*S, a=0,b=1500LL*S;
    while(b-a>1) {I m=(a+b)/2; if(m*m<=v) a=m;else b=m;}
    return a+(upper && a*a!=v);
}
static I term(I len,I dim) {return upprod(len,hi(dim));}
static double logdim(I d) {return log2((double)d);}
static double hyp(I x,I y) {return hypot((double)x,(double)y);}

/* Proposal only. Restrict the search to centers on the horizontal midline. */
static Shape search(Problem p) {
    const I x=100;
    double n=logdim(p.d), m=logdim(p.n), h=logdim(maxI(1,p.h));
    double a=log2(1.0+3.0/p.e),v=(double)p.b/(p.q+p.b),best=-INFINITY;
    Shape ans={100,28,85,16,93};
    for(I y=1;y<=100;y++){
        double f[101],g[101], cost=INFINITY,star=INFINITY;
        Shape s={x,y,0,0,0};
        for(I i=0;i<=x;i++){
            f[i]=2*n*hyp(i,y);g[i]=2*(n+m)*hyp(x-i,y);
            if(f[i]+g[i]<star) {star=f[i]+g[i];s.o=i;}
        }
        for(I i=0;i<=x;i++) for(I j=i;j<=x;j++) {
            double z=f[i]+g[j]+(j-i)*h;
            if(z<cost){cost=z;s.l=i;s.k=j;}
        }
        double w=2*n*hyp(x,2*y)+2*y*m, D=x+2*y, z=0;
        if(p.r) z+=exp2(2*y*(logdim(p.r)-m)/D);
        if(p.t) z+=exp2((2*x*n+2*y*logdim(p.t)-w)/D);
        if(p.h) z+=exp2((cost-w)/D);
        double score=-(1-a-v)*log2(z)-(a+v)*(star-w)/D;
        if(score>best){best=score;ans=s;}
    }
    return ans;
}

/* Upper bound H(theta,alpha,beta). In the ordered case monotonicity of
   entropy suffices. Else H<=log2(3) is safe. */
static I entropy(I a,I v) {
    I t=S-a-v;
    if(t<maxI(a,v))return hi(3);
    I x[3]={t,a,v},sum=0;
    for(int i=0;i<3;i++)if(x[i]) sum+=upprod(x[i],F*S-lo(x[i]));
    return sum;
}
/* Choose rational p_i/P. The bound U<=max_i(W_i+Delta log2(P/p_i))
   is true for every such distribution. Its quality alone uses libm. */
static void weights(Bound *b,I active[3]){
    I m=0,left=P;int j=0;
    for(int i=0;i<3;i++)if(active[i]&&b->A[i]>=m){m=b->A[i];j=i;}
    double v[3]={0},sum=0;
    for(int i=0;i<3;i++)if(active[i]){
        v[i]=exp2((double)(b->A[i]-m)/(S*b->delta));sum+=v[i];
    }
    for(int i=0;i<3;i++)if(active[i]&&i!=j) {
        double f=P*v[i]/sum;
        I u=(f>=1 && f<P)?(I)f:1;
        b->p[i]=minI(left-3,u);left-=b->p[i];
    }
    b->p[j]=left;
}
static Bound check(Problem p,Shape s){
    I x=s.x,y=s.y,dl=dist(x,2*y,0),du=dist(x,2*y,1);
    Bound b={0};
    b.delta=x+2*y;
    b.W=2*downprod(dl,lo(p.d))+2*y*lo(p.n);
    if(p.r)b.A[0]=2*term(du,p.d)+2*y*hi(p.r);
    if(p.t)b.A[1]=2*x*hi(p.d)+2*y*hi(p.t);
    I right=hi(p.n)+hi(p.d);
    if(p.h)b.A[2]=2*term(dist(s.l,y,1),p.d)+
        2*upprod(dist(x-s.k,y,1),right)+(s.k-s.l)*hi(p.h);
    b.chi=2*term(dist(s.o,y,1),p.d)+2*upprod(dist(x-s.o,y,1),right)-b.W;
    I active[3]={p.r,p.t,p.h},cap=0;
    weights(&b,active);
    for(int i=0;i<3;i++)if(active[i]){
        if(b.p[i]<=0) abort();
        cap=maxI(cap,b.A[i]+b.delta*(28*S-lo(b.p[i])));
    }
    if(b.p[0]+b.p[1]+b.p[2]!=P)abort();
    b.gap=b.W-cap;
    b.alpha=hi(p.e+3)-lo(p.e);
    b.beta=up(p.b*S,p.b+p.q);
    I v=b.alpha+b.beta;
    b.entropy=entropy(b.alpha,b.beta);
    /* Scaled by S^2. Nonpositive theta or gap can never certify. */
    b.margin=(v<S && b.gap>0)?(S-v)*b.gap-v*b.chi-S*b.delta*b.entropy:0;
    return b;
}


/* Lower bound on required rank after pinning q and one K feature. */
static I pinned(Problem p){
    I a=S-up(S,p.e*p.e);
    I l=hi(p.e+2)-lo(p.e); /* epsilon/sqrt(1-eps^2) <= 2/E */
    I frac=downprod(a,(p.q*S-l)/(p.q+p.b));
    return up(frac*p.n*p.d,S);
}
static I ceilLog4(I d){
    I v=1,i=0;while(v<d){v*=4;i++;}return i;
}
/* Integer form of the grouped contraction inequality in the paper.
   Its two products fit in 117 bits. GCC / Clang __int128 suffices. */
typedef __int128 Wide;
static I grouped(Problem p){
    I d=p.d,B=p.b+p.q,delta=p.q-11-ceilLog4(d);
    if(delta<=0 || d<256 || p.e<256) return 0;
    for(I g=1;g<=d;g++){
        if(d%g)continue;
        if((Wide)p.h*g*g*B>=(Wide)d*d)continue;
        Wide lhs=(Wide)5*B*(p.r*g*g+p.t)*d*d;
        Wide rhs=(Wide)delta*p.n*g*g*((Wide)d*d-(Wide)B*p.h*g*g);
        if(lhs<rhs)return g;
    }
    return 0;
}
static void usage(void){
    fprintf(stderr,"Usage: atgcheck [N d r t h b Q E [x y o left right]]\n"
        "Default: 4096 512 9 4096 512 2 62 256. Relative error <= 1/E.\n"
        "An omitted rectangle is searched automatically. See README.md.\n");
}
static I readarg(const char *s){
    char *end;errno=0;long long x=strtoll(s,&end,10);
    if(errno || *end || s==end || x<0 || x>S){usage();exit(2);}
    return (I)x;
}
#ifndef TESTING
int main(int argc,char **argv){
    if(argc!=1 && argc!=9 && argc!=14){usage();return 2;}
    I v[13]={4096,512,9,4096,512,2,62,256};
    for(int i=1;i<argc;i++)v[i-1]=readarg(argv[i]);
    Problem p={v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]};
    if(!p.n || !p.d || !(p.r+p.t+p.h) || !p.q || p.q>4096 || p.b>4096 || p.e<2){
        usage();return 2;
    }
    Shape s=argc==14?(Shape){v[8],v[9],v[10],v[11],v[12]}:search(p);
    if(s.x<1 || s.y<1 || s.x>1000 || s.y>500 || s.o>s.x || s.k>s.x || s.l>s.k){
        usage();return 2;
    }
    Bound b=check(p,s);
    I need=pinned(p),cap=p.r*p.d+p.t+p.h*p.n,g=grouped(p);
    printf("Replay: ./atgcheck");
    for(int i=0;i<8;i++)printf(" %"PRId64,v[i]);
    printf(" %"PRId64" %"PRId64" %"PRId64" %"PRId64" %"PRId64"\n",s.x,s.y,s.o,s.l,s.k);
    printf("Pinning: required >= %"PRId64", cap <= %"PRId64"  %s\n",
           need,cap,need>cap?"EXCLUDED":"unresolved");
    printf("Grouped contraction: %s",g?"EXCLUDED":"unresolved");
    if(g)printf(" (g=%"PRId64")",g);
    printf("\nBranch weights / %d: %"PRId64" %"PRId64" %"PRId64"\n",P,b.p[0],b.p[1],b.p[2]);
    printf("Planar bounds (rounded for display): gap %.7f, hub excess %.7f, entropy %.7f\n",
           (double)b.gap/S,(double)b.chi/S,(double)b.entropy/S);
    if(b.gap>0 && b.alpha+b.beta<S)
        printf("Planar margin lower bound: %"PRId64"/1099511627776 (%.8f)\n",
                b.margin,(double)b.margin/S/S);
    else printf("No positive gap or theta certified.\n");
    printf("Planar test: %s\n",b.margin>0?"EXCLUDED":"unresolved");
    puts(need>cap || g || b.margin>0?"RESULT: EXCLUDED under the stated model":
         "RESULT: UNRESOLVED (no feasibility claim)");
    return 0;
}
#endif
