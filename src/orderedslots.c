/* orderedslots.c - the booking equilibrium of randomdemand.c when a share phi of the slots goes to the most urgent requests first and the rest is blind.
   phi = 0 is first-come booking (Eq. (1)), phi = 1 serves the most urgent first. Premium pickups stay blind and are chosen by the owners in every case.
   Used for the comparison of service orders (Section 6.2) and for other choice rules and end charges (Section 7.6). Same merged graph and same iteration as randomdemand.c, with slot odds by class. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MK 16
typedef struct { int T,m,K,J,freeze,gain; double q,s,nu,lam,g,e,tau,Dbar,phi,gend,w[MK]; double *c,*d,*z,*f; int *act,*na,*nx; double *P,*b0,*pi,*rho,*beta,*U; } H;
#define SN(t,o,c) (((size_t)(t)*2+(o))*h->K+(c))
static inline double lg(double z){return z>40?1:z<-40?0:1/(1+exp(-z));}
void* so_new(int T,int m,int K,int J,double q,double s,double nu,double lam,double g,double e,double tau,double phi,const double*w,const double*c,const double*d,const double*z,const double*f){
  H*h=calloc(1,sizeof(H));h->T=T;h->m=m;h->K=K;h->J=J;h->q=q;h->s=s;h->nu=nu;h->lam=lam;h->g=g;h->e=e;h->tau=tau;h->phi=phi;h->gend=g;memcpy(h->w,w,m*8);
#define CP(a,n) h->a=malloc((n)*8);memcpy(h->a,a,(n)*8)
  CP(c,T);CP(d,(size_t)T*m);CP(z,J);CP(f,J);double D=0;for(int i=0;i<T*m;i++)D+=d[i];h->Dbar=D/T;size_t n=(size_t)T*2*K,N=n*J;
  h->act=malloc(n*4);h->na=calloc(T+1,4);h->nx=malloc(N*4);h->P=calloc(n,8);h->b0=calloc(n*m,8);h->pi=calloc(N*m,8);h->rho=calloc(N,8);h->beta=calloc(N*m,8);h->U=calloc(n*m,8);return h;}
void so_free(void*v){H*h=v;free(h->c);free(h->d);free(h->z);free(h->f);free(h->act);free(h->na);free(h->nx);free(h->P);free(h->b0);free(h->pi);free(h->rho);free(h->beta);free(h->U);free(h);}
/* gend: charge for a box left at the end, if it differs from the premium price; gain = 1: owners smooth the expected gain (1-nu)*rho*(W-g) instead of W-g */
void so_variant(void*v,double gend,int gain){H*h=v;h->gend=gend;h->gain=gain;}
void so_cold(void*v){H*h=v;size_t N=(size_t)h->T*2*h->K*h->J;for(size_t i=0;i<N;i++)h->nx[i]=-1;memset(h->beta,0,N*h->m*8);}
static double fwd(H*h,const double*x,double step,double*gap,int*fl){int T=h->T,m=h->m,K=h->K,J=h->J,n=0;double gp=0,tot=0,a_=1-h->nu;*fl=0;memset(h->P,0,(size_t)T*2*K*8);
  for(int o=1;o>=0;o--){double p=o?1-h->q:h->q;if(p>0){size_t i=SN(0,o,0);h->P[i]=p;for(int k=0;k<m;k++)h->b0[i*m+k]=0;h->act[n++]=i;}}h->na[0]=0;
  for(int t=0;t<T;t++){int a0=h->na[t],a1=n;h->na[t+1]=n;for(int a=a0;a<a1;a++){size_t i=h->act[a];int o=(i/K)&1;double P=h->P[i],*b0=h->b0+i*m,po=o?1-h->q:1-h->s;for(int k=0;k<m;k++)b0[k]/=P;
      for(int j=0;j<J;j++){size_t y=i*J+j;double r[MK],b[MK],B=0,c=0,p=P*h->f[j],R=0;for(int k=0;k<m;k++){r[k]=b0[k]+h->d[t*m+k]*h->z[j];R+=r[k];}
        if(o){double pr=R>x[t]?x[t]/R:1,left=x[t],E=0,pk[MK],u[MK],yy=0;int fresh=h->nx[y]<0;double st=fresh?1:step;
          for(int k=0;k<m;k++){double gr=r[k]<left?r[k]:left;left-=gr;pk[k]=(1-h->phi)*pr+h->phi*(r[k]>1e-12?gr/r[k]:1);u[k]=(1-pk[k])*r[k];E+=u[k]*h->beta[y*m+k];}
          double rn=E>h->e?h->e/E:1;for(int k=0;k<m;k++){double v=u[k]*h->beta[y*m+k]*rn;yy+=v;b[k]=h->nu*r[k]+a_*(u[k]-v);double*q=h->pi+y*m+k;gp+=p*r[k]*fabs(pk[k]-*q)*(fresh?1:1);*q+=st*(pk[k]-*q);}
          gp+=p*E*fabs(rn-h->rho[y]);h->rho[y]+=st*(rn-h->rho[y]);c+=h->g*a_*yy;}
        else memcpy(b,r,m*8);
        for(int k=0;k<m;k++){B+=b[k];c+=b[k]*(h->w[k]+h->lam);}if(t==T-1)c+=B*h->gend;tot+=p*c;
        int z=(int)(K*B/(B+2*h->Dbar));if(z>=K)z=K-1;if(h->freeze&&h->nx[y]>=0)z=h->nx[y];if(z!=h->nx[y]){(*fl)++;h->nx[y]=z;}
        if(t<T-1)for(int u=1;u>=0;u--){double q=p*(u?po:1-po);if(q<=0)continue;size_t v=SN(t+1,u,z);if(h->P[v]==0){for(int k=0;k<m;k++)h->b0[v*m+k]=0;h->act[n++]=v;}h->P[v]+=q;for(int k=0;k<m;k++)h->b0[v*m+k]+=q*b[k];}}}}
  h->na[T]=n;*gap=gp;return tot;}
static void bwd(H*h){int T=h->T,m=h->m,K=h->K,J=h->J;for(int t=T-1;t>=0;t--)for(int a=h->na[t];a<h->na[t+1];a++){size_t i=h->act[a];int o=(i/K)&1;double po=o?1-h->q:1-h->s,*u=h->U+i*m;memset(u,0,m*8);
    for(int j=0;j<J;j++){size_t y=i*J+j;int z=h->nx[y];for(int k=0;k<m;k++){double W=h->w[k];if(t==T-1)W+=h->gend;else{if(po>0)W+=po*h->U[SN(t+1,1,z)*m+k];if(po<1)W+=(1-po)*h->U[SN(t+1,0,z)*m+k];}double v=W;
        if(o){double be=lg((h->gain?(1-h->nu)*h->rho[y]:1)*(W-h->g)/h->tau);h->beta[y*m+k]=be;v=h->nu*W+(1-h->nu)*(1-h->pi[y*m+k])*(W-be*h->rho[y]*(W-h->g));}u[k]+=h->f[j]*v;}}}}
double so_solve(void*v,const double*x,double tol,int maxit,double*res){H*h=v;double gap=0,st=.6,best=1e99,cost=0;int fl,since=0;h->freeze=0;
  for(int it=1;it<=maxit;it++){if(it>8)h->freeze=1;cost=fwd(h,x,st,&gap,&fl);gap/=h->Dbar*h->T;if(it>1&&gap<tol&&fl==0)break;bwd(h);if(gap<best*.95){best=gap;since=0;}else if(++since>10){st*=.6;if(st<.01)st=.01;since=0;best=gap;}}
  double sl=0;for(int t=0;t<h->T;t++)sl+=h->c[t]*x[t];if(res)*res=gap;return cost+sl;}
double so_search(void*v,double*x,const double*steps,int ns,int reach,int maxpass,double tol){H*h=v;int T=h->T;double z=so_solve(h,x,tol,300,0);
#define TRY(i,di,j,dj) ({int ok=0;double oi=x[i],oj=(j)>=0?x[j]:0;if(oi+(di)>=0&&((j)<0||oj+(dj)>=0)){x[i]=oi+(di);if((j)>=0)x[j]=oj+(dj);double z2=so_solve(h,x,tol,300,0);if(z2<z-1e-5*fabs(z)){z=z2;ok=1;}else{x[i]=oi;if((j)>=0)x[j]=oj;}}ok;})
  for(int q=0;q<ns;q++){double st=steps[q];int go=1,ps=0;while(go&&ps<maxpass){go=0;ps++;for(int t=0;t<T;t++){double dn=x[t]<st?x[t]:st;if(TRY(t,st,-1,0)||(dn>0&&TRY(t,-dn,-1,0)))go=1;
    for(int u=t-reach;u<=t+reach;u++){if(u<0||u>=T||u==t)continue;double b=x[t]<st?x[t]:st;if(b>0&&TRY(t,-b,u,b))go=1;}}}}return z;}
