/* randomdemand.c - first-come booking when both the gate and daily demand are random (Sections 3 to 5).
   Demand of day t is d[t][k]*xi, xi = z[j] with chance f[j], independent between days and of the gate; J = 1, z = 1 is known demand.
   MERGED GRAPH  start node (t, o, c): day t, gate state o, size class c of yesterday's backlog; it keeps the average backlog of the histories entering it.
   Day node (t, o, c, j): start node plus the demand outcome. At most 2*K start nodes and 2*K*J day nodes a day, so one pass costs O(T*K*J*m).
   The size class of a backlog of B boxes is the integer part of K*B/(B+2*mean daily demand). */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MK 16
typedef struct { int T,m,K,J,freeze; double q,s,nu,lam,g,e,tau,Dbar,w[MK]; double *c,*d,*z,*f;
  int *act,*na;                       /* active start nodes by day */
  double *P,*b0,*Sm,*Am;              /* start nodes: mass, average backlog, worst and expected backlog error entering */
  double *pi,*rho,*b,*beta,*W,*VW,*S; /* day nodes */
  double *Ub,*Vb; int *nx; } H;       /* Ub, Vb: value of a start node before demand is seen; nx: class of the backlog left */
#define SN(t,o,c) (((size_t)(t)*2+(o))*h->K+(c))
static inline double lg(double z){return z>40?1:z<-40?0:1/(1+exp(-z));}
void* rd_new(int T,int m,int K,int J,double q,double s,double nu,double lam,double g,double e,double tau,const double*w,const double*c,const double*d,const double*z,const double*f){
  H*h=calloc(1,sizeof(H));h->T=T;h->m=m;h->K=K;h->J=J;h->q=q;h->s=s;h->nu=nu;h->lam=lam;h->g=g;h->e=e;h->tau=tau;memcpy(h->w,w,m*8);
#define CP(a,n) h->a=malloc((n)*8);memcpy(h->a,a,(n)*8)
  CP(c,T);CP(d,(size_t)T*m);CP(z,J);CP(f,J); double D=0;for(int i=0;i<T*m;i++)D+=d[i];h->Dbar=D/T;
  size_t n=(size_t)T*2*K,N=n*J; h->act=malloc(n*sizeof(int));h->na=calloc(T+1,sizeof(int));h->nx=malloc(N*sizeof(int));for(size_t i=0;i<N;i++)h->nx[i]=-1;
#define A8(a,n) h->a=calloc(n,8)
  A8(P,n);A8(b0,n*m);A8(Sm,n);A8(Am,n);A8(pi,N);A8(rho,N);A8(b,N*m);A8(beta,N*m);A8(W,N*m);A8(VW,N*m);A8(S,N);A8(Ub,n*m);A8(Vb,n*m);return h;}
void rd_free(void*v){H*h=v;free(h->c);free(h->d);free(h->z);free(h->f);free(h->act);free(h->na);free(h->nx);free(h->P);free(h->b0);free(h->Sm);free(h->Am);free(h->pi);free(h->rho);free(h->b);free(h->beta);free(h->W);free(h->VW);free(h->S);free(h->Ub);free(h->Vb);free(h);}
void rd_cold(void*v){H*h=v;size_t N=(size_t)h->T*2*h->K*h->J;for(size_t i=0;i<N;i++)h->nx[i]=-1;for(size_t i=0;i<N*h->m;i++)h->beta[i]=0;}
/* one open day; b = backlog left. Returns granted premium pickups */
static inline double day(int m,double x,double e,double nu,const double*r,const double*beta,double*b,double*R_,double*pi,double*E_,double*rho){
  double R=0,E=0,y=0;for(int k=0;k<m;k++)R+=r[k];double p=R>x?x/R:1;for(int k=0;k<m;k++){b[k]=(1-p)*r[k];E+=b[k]*beta[k];}double o=E>e?e/E:1;
  for(int k=0;k<m;k++){double v=b[k]*beta[k]*o;y+=v;b[k]=nu*r[k]+(1-nu)*(b[k]-v);}*R_=R;*pi=p;*E_=E;*rho=o;return y;}
static inline int cls(H*h,double B){int c=(int)(h->K*B/(B+2*h->Dbar));return c>=h->K?h->K-1:c;}
/* forward pass. step: how far the expected odds move. out: cost without slots, completed premium pickups, box-days, boxes left */
static double fwd(H*h,const double*x,double step,double*gap,int*fl,double*out){int T=h->T,m=h->m,K=h->K,J=h->J,n=0;double gp=0;*fl=0;memset(out,0,32);memset(h->P,0,(size_t)T*2*K*8);
  for(int o=1;o>=0;o--){double p=o?1-h->q:h->q;if(p>0){int i=SN(0,o,0);h->P[i]=p;for(int k=0;k<m;k++)h->b0[(size_t)i*m+k]=0;h->act[n++]=i;}} h->na[0]=0;
  for(int t=0;t<T;t++){int a0=h->na[t],a1=n;h->na[t+1]=n;
    for(int a=a0;a<a1;a++){size_t i=h->act[a];int o=(i/K)&1;double P=h->P[i],*b0=h->b0+i*m;for(int k=0;k<m;k++)b0[k]/=P;double po=o?1-h->q:1-h->s;
      for(int j=0;j<J;j++){size_t y=i*J+j;double*b=h->b+y*m,r[MK],B=0,c=0,p=P*h->f[j];for(int k=0;k<m;k++)r[k]=b0[k]+h->d[t*m+k]*h->z[j];
        if(o){double R,pn,E,rn,u=(1-h->nu)*day(m,x[t],h->e,h->nu,r,h->beta+y*m,b,&R,&pn,&E,&rn);int fresh=h->nx[y]<0;double st=fresh?1:step;c+=h->g*u;out[1]+=p*u;gp+=p*(R*fabs(pn-h->pi[y])+E*fabs(rn-h->rho[y]));if(fresh){h->pi[y]=pn;h->rho[y]=rn;}else{h->pi[y]+=st*(pn-h->pi[y]);h->rho[y]+=st*(rn-h->rho[y]);}}
        else memcpy(b,r,m*8);
        for(int k=0;k<m;k++){B+=b[k];c+=b[k]*(h->w[k]+h->lam);} out[2]+=p*B; if(t==T-1){c+=B*h->g;out[3]+=p*B;} out[0]+=p*c;
        int z=h->freeze&&h->nx[y]>=0?h->nx[y]:cls(h,B); if(z!=h->nx[y]){(*fl)++;h->nx[y]=z;}
        if(t<T-1)for(int u=1;u>=0;u--){double pr=p*(u?po:1-po);if(pr<=0)continue;size_t v=SN(t+1,u,z);if(h->P[v]==0){for(int k=0;k<m;k++)h->b0[v*m+k]=0;h->act[n++]=v;}h->P[v]+=pr;for(int k=0;k<m;k++)h->b0[v*m+k]+=pr*b[k];}}}}
  h->na[T]=n;*gap=gp;return out[0];}
/* backward pass; exact=1 gives best replies to the expected odds */
static void bwd(H*h,int exact){int T=h->T,m=h->m,K=h->K,J=h->J;double*U=exact?h->Vb:h->Ub,*WW=exact?h->VW:h->W;
  for(int t=T-1;t>=0;t--)for(int a=h->na[t];a<h->na[t+1];a++){size_t i=h->act[a];int o=(i/K)&1;double po=o?1-h->q:1-h->s;double*u=U+i*m;memset(u,0,m*8);
    for(int j=0;j<J;j++){size_t y=i*J+j;int z=h->nx[y];for(int k=0;k<m;k++){double W=h->w[k];if(t==T-1)W+=h->g;else{if(po>0)W+=po*U[SN(t+1,1,z)*m+k];if(po<1)W+=(1-po)*U[SN(t+1,0,z)*m+k];}WW[y*m+k]=W;double v=W;
        if(o){double G;if(exact)G=W>h->g?W-h->rho[y]*(W-h->g):W;else{double be=lg((W-h->g)/h->tau);h->beta[y*m+k]=be;G=W-be*h->rho[y]*(W-h->g);}v=h->nu*W+(1-h->nu)*(1-h->pi[y])*G;}u[k]+=h->f[j]*v;}}}}
double rd_solve(void*v,const double*x,double tol,int maxit,double*info){H*h=v;double gap=0,out[4],st=.6,best=1e99,cost=0;int fl,since=0,it;h->freeze=0;
  for(it=1;it<=maxit;it++){if(it>8)h->freeze=1;cost=fwd(h,x,st,&gap,&fl,out);gap/=h->Dbar*h->T;if(it>1&&gap<tol&&fl==0)break;bwd(h,0);if(gap<best*.95){best=gap;since=0;}else if(++since>10){st*=.6;if(st<.01)st=.01;since=0;best=gap;}}
  double sl=0;for(int t=0;t<h->T;t++)sl+=h->c[t]*x[t];if(info){info[0]=gap;info[1]=it;info[2]=out[1];info[3]=out[2];info[4]=out[3];info[5]=(double)h->na[h->T]*h->J;}return cost+sl;}
/* error bounds of Theorem 1(a),(b): o[0] cost bound, o[1] largest displacement, o[2] average displacement, o[3] largest backlog-error bound */
void rd_bounds(void*v,const double*x,double*o){H*h=v;int T=h->T,m=h->m,K=h->K,J=h->J;size_t n=(size_t)T*2*K;memset(h->Sm,0,n*8);memset(h->Am,0,n*8);memset(o,0,32);double nu=h->nu;
  for(int t=0;t<T;t++)for(int a=h->na[t];a<h->na[t+1];a++){size_t i=h->act[a];int op=(i/K)&1;double S0=h->Sm[i],A0=h->Am[i]/h->P[i],po=op?1-h->q:1-h->s;
    for(int j=0;j<J;j++){size_t y=i*J+j;double S=S0,A=A0,p=h->P[i]*h->f[j];if(op){double R=0;for(int k=0;k<m;k++)R+=h->b0[i*m+k]+h->d[t*m+k]*h->z[j];double M=(R+S0>x[t]?R+S0-x[t]:0)+(R>x[t]?R-x[t]:0);S=nu*S0+(1-nu)*(S0<M?S0:M);A=nu*A0+(1-nu)*(A0<M?A0:M);}
      o[0]+=p*((h->w[0]+h->lam+(t==T-1?h->g:0))*A+(op?(1-nu)*h->g*A0:0));if(S>o[3])o[3]=S;
      if(t<T-1)for(int u=0;u<2;u++){double pr=u?po:1-po;if(pr<=0)continue;size_t z=SN(t+1,u,h->nx[y]);double D=0;for(int k=0;k<m;k++)D+=fabs(h->b[y*m+k]-h->b0[z*m+k]);if(D>o[1])o[1]=D;o[2]+=p*pr*D/(T-1);if(S+D>h->Sm[z])h->Sm[z]=S+D;h->Am[z]+=p*pr*(A+D);}}}}
static unsigned long long sd;static inline double rnd(void){sd^=sd<<13;sd^=sd>>7;sd^=sd<<17;return (sd>>11)*(1.0/9007199254740992.0);}
/* true histories under the graph's choices. Closures drawn with chance qs and reweighted. o: mean and s.e. of true minus graph cost, mean and s.e. of the bound on the owners' total gain */
void rd_certify(void*v,const double*x,long n,double qs,long seed,double*o){H*h=v;int T=h->T,m=h->m,K=h->K,J=h->J;bwd(h,1);sd=88172645463325252ULL^((unsigned long long)seed*2654435761ULL);for(int i=0;i<20;i++)rnd();if(qs<h->q||h->q<=0)qs=h->q;
  /* control: the graph's own cost along the path has the graph's cost as its mean */
  double a1=0,a2=0,g1=0,g2=0,own0=0;for(int t=0;t<T;t++)for(int a=h->na[t];a<h->na[t+1];a++){size_t i=h->act[a];int op=(i/K)&1;for(int j=0;j<J;j++){size_t y=i*J+j;double p=h->P[i]*h->f[j],B=0,c=0,u=0;for(int k=0;k<m;k++){double b=h->b[y*m+k];B+=b;c+=b*h->w[k];}
      if(op){double r[MK],bb[MK],R,pi,E,rho;for(int k=0;k<m;k++)r[k]=h->b0[i*m+k]+h->d[t*m+k]*h->z[j];u=(1-h->nu)*day(m,x[t],h->e,h->nu,r,h->beta+y*m,bb,&R,&pi,&E,&rho);}own0+=p*(c+h->g*u+(t==T-1?h->g*B:0));
      for(int k=0;k<m;k++){double W=h->VW[y*m+k],G=W>h->g?W-h->rho[y]*(W-h->g):W,U=op?h->nu*W+(1-h->nu)*(1-h->pi[y])*G:W;own0-=p*h->d[t*m+k]*h->z[j]*U;}}}
  for(long w=0;w<n;w++){double b[MK]={0},N[MK]={0},wt=1,dc=0,dg=0,pn=0;int o_=1,c=0;
    for(int t=0;t<T;t++){double pc=o_?h->q:h->s,ps=o_?qs:h->s;int cl=rnd()<ps;wt*=cl?pc/ps:(1-pc)/(1-ps);o_=!cl;double u=rnd(),F=0;int j=0;for(;j<J-1;j++){F+=h->f[j];if(u<F)break;}
      size_t i=SN(t,o_,c),y=i*J+j;double r[MK],nb[MK],B=0,GB=0,co=0,gc=0,yy=0,gy=0;const double*gb=h->b+y*m;for(int k=0;k<m;k++){double d=h->d[t*m+k]*h->z[j];r[k]=b[k]+d;N[k]+=d;}
      if(o_){double R,pi,E,rho,gr[MK],t2[MK],a_,b_,c_,d_;yy=(1-h->nu)*day(m,x[t],h->e,h->nu,r,h->beta+y*m,nb,&R,&pi,&E,&rho);for(int k=0;k<m;k++)gr[k]=h->b0[i*m+k]+h->d[t*m+k]*h->z[j];gy=(1-h->nu)*day(m,x[t],h->e,h->nu,gr,h->beta+y*m,t2,&a_,&b_,&c_,&d_);
        for(int k=0;k<m;k++){double W=h->VW[y*m+k],G=W>h->g?W-h->rho[y]*(W-h->g):W,V=h->nu*W+(1-h->nu)*(1-h->pi[y])*G,G2=W>h->g?W-rho*(W-h->g):W,Q=h->nu*W+(1-h->nu)*(1-pi)*G2;if(V>Q+1e-9)pn+=N[k]*(V-Q);N[k]*=h->nu+(1-h->nu)*(1-pi);}}
      else memcpy(nb,r,m*8);
      for(int k=0;k<m;k++){B+=nb[k];GB+=gb[k];co+=nb[k]*h->w[k];gc+=gb[k]*h->w[k];b[k]=nb[k];}double en=t==T-1?h->g:0;dg+=co-gc+h->g*(yy-gy)+en*(B-GB);dc+=co-gc+h->g*(yy-gy)+(en+h->lam)*(B-GB);c=h->nx[y];}
    a1+=wt*dc;a2+=wt*wt*dc*dc;double z=wt*(dg+pn);g1+=z;g2+=z*z;}
  o[0]=a1/n;o[1]=sqrt((a2/n-o[0]*o[0])/n);g1/=n;o[2]=own0+g1;o[3]=sqrt((g2/n-g1*g1)/n);}
static int mv(H*h,double*x,int i,double di,int j,double dj,double*z,double tol,int*ev){double oi=x[i],oj=j>=0?x[j]:0;if(oi+di<0||(j>=0&&oj+dj<0))return 0;x[i]=oi+di;if(j>=0)x[j]=oj+dj;double z2=rd_solve(h,x,tol,300,0);(*ev)++;if(z2<*z-1e-5*fabs(*z)){*z=z2;return 1;}x[i]=oi;if(j>=0)x[j]=oj;return 0;}
double rd_search(void*v,double*x,const double*steps,int ns,int reach,int maxpass,double tol,int maxev,int*ev){H*h=v;int T=h->T;double z=rd_solve(h,x,tol,300,0);(*ev)++;
  for(int q=0;q<ns;q++){double st=steps[q];int go=1,ps=0;while(go&&ps<maxpass){go=0;ps++;for(int t=0;t<T;t++){if(*ev>=maxev)return z;double dn=x[t]<st?x[t]:st;if(mv(h,x,t,st,-1,0,&z,tol,ev)||(dn>0&&mv(h,x,t,-dn,-1,0,&z,tol,ev)))go=1;
    for(int u=t-reach;u<=t+reach;u++){if(u<0||u>=T||u==t)continue;double b=x[t]<st?x[t]:st;if(b>0&&mv(h,x,t,-b,u,b,&z,tol,ev))go=1;}}}}return z;}
/* export of the active graph. First call with s_day = 0 returns the number of start nodes */
int rd_graph(void*v,int*s_day,int*s_open,double*s_p,int*nx1,int*nx0,double*b0,double*beta){H*h=v;int n=h->na[h->T],K=h->K,J=h->J,m=h->m;if(!s_day)return n;int*id=malloc((size_t)h->T*2*K*sizeof(int));for(int a=0;a<n;a++)id[h->act[a]]=a;
  for(int t=0;t<h->T;t++)for(int a=h->na[t];a<h->na[t+1];a++){size_t i=h->act[a];int o=(i/K)&1;s_day[a]=t+1;s_open[a]=o;s_p[a]=h->P[i];memcpy(b0+(size_t)a*m,h->b0+i*m,m*8);double po=o?1-h->q:1-h->s;
    for(int j=0;j<J;j++){size_t y=i*J+j;int z=h->nx[y];nx1[a*J+j]=t<h->T-1&&po>0?id[SN(t+1,1,z)]:-1;nx0[a*J+j]=t<h->T-1&&po<1?id[SN(t+1,0,z)]:-1;memcpy(beta+((size_t)a*J+j)*m,h->beta+y*m,m*8);}}free(id);return n;}
