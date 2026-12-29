/* foresight.c - comparison only: the same first-come booking, but owners learn the whole closure calendar once slots are set (the usual two-stage assumption).
   Average over sampled gate calendars; one booking equilibrium per calendar. Pattern search as in resetgraph.c */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MK 8
typedef struct{int T,m,n;double nu,lam,g,e,tau,w[MK],Dtot;double*c,*d,*wt,*pi,*rho;unsigned char*gate;}F;
static inline double lg(double z){return z>40?1:z<-40?0:1/(1+exp(-z));}
void* fs_new(int T,int m,int n,const unsigned char*gate,const double*wt,double nu,double lam,double g,double e,double tau,const double*w,const double*c,const double*d){F*f=calloc(1,sizeof(F));f->T=T;f->m=m;f->n=n;f->nu=nu;f->lam=lam;f->g=g;f->e=e;f->tau=tau;memcpy(f->w,w,m*8);
  f->c=malloc(T*8);memcpy(f->c,c,T*8);f->d=malloc(T*m*8);memcpy(f->d,d,T*m*8);f->wt=malloc(n*8);memcpy(f->wt,wt,n*8);f->gate=malloc((size_t)n*T);memcpy(f->gate,gate,(size_t)n*T);f->pi=malloc((size_t)n*T*8);f->rho=malloc((size_t)n*T*8);for(size_t i=0;i<(size_t)n*T;i++)f->pi[i]=f->rho[i]=1;for(int i=0;i<T*m;i++)f->Dtot+=d[i];return f;}
void fs_free(void*v){F*f=v;free(f->c);free(f->d);free(f->wt);free(f->gate);free(f->pi);free(f->rho);free(f);}
double fs_cost(void*v,const double*x,double tol){F*f=v;int T=f->T,m=f->m;double tot=0;for(int t=0;t<T;t++)tot+=f->c[t]*x[t];double*be=malloc(T*m*8);
  for(int j=0;j<f->n;j++){double*pi=f->pi+(size_t)j*T,*rho=f->rho+(size_t)j*T,cost=0,st=.6,best=1e99;const unsigned char*g=f->gate+(size_t)j*T;int since=0;
    for(int it=0;it<400;it++){double U[MK];for(int t=T-1;t>=0;t--)for(int k=0;k<m;k++){double W=f->w[k]+(t==T-1?f->g:U[k]);if(g[t]){double b=lg((W-f->g)/f->tau);be[t*m+k]=b;U[k]=f->nu*W+(1-f->nu)*(1-pi[t])*(W-b*rho[t]*(W-f->g));}else U[k]=W;}
      double b[MK]={0},gap=0;cost=0;for(int t=0;t<T;t++){double r[MK],R=0,B=0;for(int k=0;k<m;k++){r[k]=b[k]+f->d[t*m+k];R+=r[k];}
        if(g[t]){double p=R>x[t]?x[t]/R:1,E=0,y=0;for(int k=0;k<m;k++){b[k]=(1-p)*r[k];E+=b[k]*be[t*m+k];}double o=E>f->e?f->e/E:1;for(int k=0;k<m;k++){double z=b[k]*be[t*m+k]*o;y+=z;b[k]-=z;b[k]=f->nu*r[k]+(1-f->nu)*b[k];}cost+=f->g*(1-f->nu)*y;gap+=R*fabs(p-pi[t])+E*fabs(o-rho[t]);pi[t]+=st*(p-pi[t]);rho[t]+=st*(o-rho[t]);}
        else memcpy(b,r,m*8);for(int k=0;k<m;k++){cost+=b[k]*(f->w[k]+f->lam);B+=b[k];}if(t==T-1)cost+=B*f->g;}
      gap/=f->Dtot;if(gap<tol)break;if(gap<best*.95){best=gap;since=0;}else if(++since>10){st*=.6;if(st<.02)st=.02;since=0;best=gap;}}
    tot+=f->wt[j]*cost;}free(be);return tot;}
static int mv(F*f,double*x,int i,double di,int j,double dj,double*z,double tol,int*ev){double oi=x[i],oj=j>=0?x[j]:0;if(oi+di<0||(j>=0&&oj+dj<0))return 0;x[i]=oi+di;if(j>=0)x[j]=oj+dj;double z2=fs_cost(f,x,tol);(*ev)++;if(z2<*z-1e-5*fabs(*z)){*z=z2;return 1;}x[i]=oi;if(j>=0)x[j]=oj;return 0;}
double fs_search(void*v,double*x,const double*steps,int ns,int maxpass,double tol,int*ev){F*f=v;int T=f->T;double z=fs_cost(f,x,tol);for(int q=0;q<ns;q++){double st=steps[q];int m=1,ps=0;while(m&&ps<maxpass){m=0;ps++;for(int t=0;t<T;t++){double dn=x[t]<st?x[t]:st;if(mv(f,x,t,st,-1,0,&z,tol,ev)||(dn>0&&mv(f,x,t,-dn,-1,0,&z,tol,ev)))m=1;}}}return z;}
