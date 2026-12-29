/* resetgraph.c - first-come slot booking under gate closures that nobody can foresee.

   MODEL (day t = 1..T, owner classes k = 0..m-1, most urgent first)
     gate      two-state Markov chain: P(closed | open yesterday) = q, P(closed | closed yesterday) = s; open on day 0
     requests  every ready box asks for a slot on every open day: r = yesterday's backlog + boxes that become ready today
     slots     x[t] slots, handed out blind to urgency: odds pi = min(1, x[t]/sum r)
     premium   an owner without a slot may try for a premium pickup at price g; capacity e per open day; odds rho = min(1, e/tries)
     no-shows  a pickup that was granted (slot or premium) is missed with chance nu; the slot is wasted, no premium is paid, and the box asks again tomorrow
     waiting   an unserved box costs its owner w[k] and the terminal lam per day; a box left after day T costs g

   RESET GRAPH  a reset is a day that ends with no ready box waiting. A node is (day, gate states since the last reset), so its backlog
     is exact. A merged node keeps a radius: no history in it has a true backlog further than that (in boxes, summed over classes) from the node's average.
     It counts as reset only if the average plus the radius fits into today's slots, so a reset always clears every history in the node.
     A history stays exact while its probability is at least `floor` and it is at most L days past its last reset;
     otherwise it joins other histories of the same day and gate state with a backlog of similar size (see merged_node).
     Exact nodes of one day are disjoint events, so there are at most 1/floor of them; merged nodes add at most 2^M a day. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define MK 8
typedef struct {
  int T, m, M, L, cap, base, top, mask, stamp, cold, full, freeze, bylast; double q, s, nu, lam, g, e, tau, floor, w[MK], Dtot;
  double *c, *d, *D;                 /* slot cost, ready boxes [t][k], ready boxes per day */
  int *day, *len, *bits, *kid1, *kid0, *nx1, *nx0, *seen; unsigned char *merged, *clr, *open; /* node structure; kid = exact child, nx = where the history actually goes */
  double *p, *pi, *rho, *rad, *radE, *nc;               /* probability, odds owners expect, error radius at start and end of day (Lemma 2), planner cost */
  double *b0, *b, *beta, *W, *U, *VW, *VU;               /* backlog at start and end of day, premium choice, values, best-reply values */
  int *act, *na, *start;             /* nodes in use, by day */
} G;
static inline double logistic(double z){ return z > 40 ? 1 : z < -40 ? 0 : 1/(1+exp(-z)); }
static inline int root(int t,int o){ return 2*(t-1)+o; }
static inline int merge_id(const G*h,int t,int bits){ return 2*h->T+((t-1)<<h->M)+(bits&h->mask); }
static void init(G*h,int i,int t,int len,int bits,int o,int mg){h->day[i]=t;h->len[i]=len;h->bits[i]=bits&h->mask;h->open[i]=o;h->merged[i]=mg;h->kid1[i]=h->kid0[i]=-1;h->seen[i]=-9;h->clr[i]=0;h->pi[i]=h->rho[i]=1;for(int k=0;k<h->m;k++)h->beta[i*h->m+k]=0;}
static void flush(G*h){for(int i=0;i<2*h->T;i++)h->kid1[i]=h->kid0[i]=-1;for(int i=0;i<h->base;i++){h->seen[i]=-9;h->clr[i]=0;}h->top=h->base;h->cold=1;}
void* rg_new(int T,int m,int M,int L,double floor,int cap,double q,double s,double nu,double lam,double g,double e,double tau,const double*w,const double*c,const double*d){
  G*h=calloc(1,sizeof(G)); h->T=T;h->m=m;h->M=M;h->L=L;h->floor=floor;h->mask=(1<<M)-1;h->q=q;h->s=s;h->nu=nu;h->lam=lam;h->g=g;h->e=e;h->tau=tau;for(int k=0;k<m;k++)h->w[k]=w[k];
  h->c=calloc(T+1,8);h->d=calloc((size_t)(T+1)*m,8);h->D=calloc(T+1,8);
  for(int t=1;t<=T;t++){h->c[t]=c[t-1];for(int k=0;k<m;k++){h->d[t*m+k]=d[(t-1)*m+k];h->D[t]+=h->d[t*m+k];}h->Dtot+=h->D[t];}
  h->base=2*T+(T<<M); if(cap<2*h->base)cap=2*h->base; h->cap=cap; size_t n=cap,z=n*m;
#define NI(a) h->a=malloc(n*sizeof(int))
#define ND(a) h->a=calloc(n,8)
#define NZ(a) h->a=calloc(z,8)
  NI(day);NI(len);NI(bits);NI(kid1);NI(kid0);NI(nx1);NI(nx0);NI(seen);NI(act);h->merged=calloc(n,1);h->clr=calloc(n,1);h->open=calloc(n,1);ND(p);ND(pi);ND(rho);ND(rad);ND(radE);ND(nc);NZ(b0);NZ(b);NZ(beta);NZ(W);NZ(U);NZ(VW);NZ(VU);h->na=calloc(T+2,sizeof(int));h->start=calloc(T+3,sizeof(int));
  for(int t=1;t<=T;t++){for(int o=0;o<2;o++)init(h,root(t,o),t,1,(h->mask-1)|o,o,0);for(int a=0;a<(1<<M);a++)init(h,merge_id(h,t,a),t,99,a,a&1,1);}
  h->top=h->base;h->cold=1;h->stamp=1;return h;}
void rg_free(void*v){G*h=v;free(h->c);free(h->d);free(h->D);free(h->day);free(h->len);free(h->bits);free(h->kid1);free(h->kid0);free(h->nx1);free(h->nx0);free(h->seen);free(h->act);free(h->merged);free(h->clr);free(h->open);free(h->p);free(h->pi);free(h->rho);free(h->rad);free(h->radE);free(h->nc);free(h->b0);free(h->b);free(h->beta);free(h->W);free(h->U);free(h->VW);free(h->VU);free(h->na);free(h->start);free(h);}
void rg_cold(void*v){flush((G*)v);}
void rg_bylast(void*v,int on){((G*)v)->bylast=on;flush((G*)v);} /* 1: merge by the last M gate states instead (for comparison) */
/* one open day: slots, then premium. Returns premium pickups; b = backlog at the end of the day */
static inline double openday(int m,double x,double e,double nu,const double*r,const double*beta,double*b,double*S,double*pi,double*E,double*rho){
  double R=0,a=0,y=0; for(int k=0;k<m;k++)R+=r[k]; double p=R>x?x/R:1;
  for(int k=0;k<m;k++){b[k]=(1-p)*r[k];a+=b[k]*beta[k];} double o=a>e?e/a:1;
  for(int k=0;k<m;k++){double v=b[k]*beta[k]*o;y+=v;b[k]-=v;b[k]=nu*r[k]+(1-nu)*b[k];} *S=R;*pi=p;*E=a;*rho=o;return (1-nu)*y;}
/* merged node for a history with a backlog of B boxes: 2^(M-1) backlog classes, fine for small backlogs and coarser for large ones.
   Once `freeze` is set the class chosen last time is kept, so the iteration settles */
static inline int merged_node(G*h,int t,int bits,int o,double B,int prev){ if(h->bylast)return merge_id(h,t,bits); if(h->freeze&&prev>=0&&h->merged[prev]&&h->open[prev]==o)return prev;
  int K=1<<(h->M-1),z=(int)(K*B/(B+2*h->Dtot/h->T)); if(z>=K)z=K-1; return merge_id(h,t,(z<<1)|o);}
static int nextnode(G*h,int i,int reset,int o,double pr,double B,int prev){ int t=h->day[i]+1; if(reset)return root(t,o); int bits=(h->bits[i]<<1)|o;
  if(h->merged[i]||h->len[i]+1>h->L||pr<h->floor)return merged_node(h,t,bits,o,B,prev);
  int*kid=o?h->kid1:h->kid0; if(kid[i]<0){if(h->top>=h->cap){h->full=1;return merged_node(h,t,bits,o,B,prev);}int j=h->top++;init(h,j,t,h->len[i]+1,bits,o,0);kid[i]=j;} return kid[i];}
/* forward pass: masses, odds, resets and graph. Returns planner cost without slots */
static double forward(G*h,const double*x,int noreset,double step,double*gap,int*flips,double*acc){
  int T=h->T,m=h->m; int now=++h->stamp; double cost=0,gp=0; int fl=0,n=0; acc[0]=acc[1]=acc[2]=0;
  h->start[1]=0; for(int o=1;o>=0;o--){double pr=o?1-h->q:h->q;if(pr<=0)continue;int i=root(1,o);if(h->seen[i]!=now-1)h->seen[i]=-now;else h->seen[i]=now;h->act[n++]=i;h->p[i]=pr;h->rad[i]=0;for(int k=0;k<m;k++)h->b0[i*m+k]=0;}
  for(int t=1;t<=T;t++){ int a0=h->start[t],a1=n; h->start[t+1]=n;
    for(int a=a0;a<a1;a++){ int i=h->act[a],fresh=h->seen[i]<0; h->seen[i]=now; if(fresh)fl++; double P=h->p[i],r[MK],*b=h->b+(size_t)i*m,*b0=h->b0+(size_t)i*m,S=0,nc=0;
      for(int k=0;k<m;k++){b0[k]/=P;r[k]=b0[k]+h->d[t*m+k];S+=r[k];}
      int open=h->open[i],reset;
      if(open){double pn,rn,E,R,y=openday(m,x[t-1],h->e,h->nu,r,h->beta+(size_t)i*m,b,&R,&pn,&E,&rn),st=fresh?1:step; nc+=y*h->g;acc[0]+=P*y;
        gp+=P*(S*fabs(pn-h->pi[i])+E*fabs(rn-h->rho[i])); h->pi[i]+=st*(pn-h->pi[i]);h->rho[i]+=st*(rn-h->rho[i]);
        double ex=S+h->rad[i]-x[t-1],q=(ex>0?ex:0)+(S>x[t-1]?S-x[t-1]:0); h->radE[i]=h->nu*h->rad[i]+(1-h->nu)*(q<h->rad[i]?q:h->rad[i]); reset=ex<=1e-12*x[t-1];
      } else { for(int k=0;k<m;k++)b[k]=r[k]; h->radE[i]=h->rad[i]; reset=S+h->rad[i]<=0; }
      if(noreset)reset=0; if(reset!=h->clr[i]){h->clr[i]=reset;fl++;} if(reset){h->radE[i]=h->nu*h->rad[i]; if(h->nu>0)reset=0; /* with no-shows a box always waits, so nothing is shared exactly; the error still shrinks by nu */}
      double B=0;for(int k=0;k<m;k++){nc+=b[k]*(h->w[k]+h->lam);B+=b[k];} acc[1]+=P*B; int pv[2]={fresh?-1:h->nx0[i],fresh?-1:h->nx1[i]}; h->nx1[i]=h->nx0[i]=-1;
      if(t==T){nc+=B*h->g;acc[2]+=P*B;}
      else {double po=open?1-h->q:1-h->s; for(int o=1;o>=0;o--){double pr=P*(o?po:1-po); if(pr<=0)continue; int j=nextnode(h,i,reset,o,pr,B,pv[o]); if(o)h->nx1[i]=j;else h->nx0[i]=j;
          int sj=h->seen[j]; if(sj!=now&&sj!=-now){h->seen[j]=sj==now-1?now:-now;h->act[n++]=j;h->p[j]=0;h->rad[j]=0;for(int k=0;k<m;k++)h->b0[(size_t)j*m+k]=0;}
          h->p[j]+=pr; for(int k=0;k<m;k++)h->b0[(size_t)j*m+k]+=pr*b[k];}}
      h->nc[i]=nc; cost+=P*nc; }
    if(t<T)for(int a=a0;a<a1;a++){int i=h->act[a];for(int o=0;o<2;o++){int j=o?h->nx1[i]:h->nx0[i];if(j<0||!h->merged[j])continue;double z=h->radE[i];for(int k=0;k<m;k++)z+=fabs(h->b[(size_t)i*m+k]-h->b0[(size_t)j*m+k]/h->p[j]);if(z>h->rad[j])h->rad[j]=z;}}
  } h->start[T+1]=n; *gap=gp;*flips=fl;return cost;}
/* backward pass. exact=0: smoothed premium choice (the strategies); exact=1: best reply to the expected odds (values VW, VU) */
static void backward(G*h,int exact){ int T=h->T,m=h->m; double*WW=exact?h->VW:h->W,*UU=exact?h->VU:h->U;
  for(int a=h->start[T+1]-1;a>=0;a--){int i=h->act[a],t=h->day[i],open=h->open[i];double nu=h->nu,po=open?1-h->q:1-h->s,pi=h->pi[i],rho=h->rho[i];const double*u1=h->nx1[i]>=0?UU+(size_t)h->nx1[i]*m:0,*u0=h->nx0[i]>=0?UU+(size_t)h->nx0[i]*m:0; size_t z=(size_t)i*m;
    for(int k=0;k<m;k++){double W=h->w[k]+(t==T?h->g:(u1?po*u1[k]:0)+(u0?(1-po)*u0[k]:0));WW[z+k]=W;
      if(!open)UU[z+k]=W; else if(exact)UU[z+k]=nu*W+(1-nu)*(1-pi)*(W>h->g?W-rho*(W-h->g):W);
      else {double be=logistic((W-h->g)/h->tau);h->beta[z+k]=be;UU[z+k]=nu*W+(1-nu)*(1-pi)*(W-be*rho*(W-h->g));}}}}
/* solve the booking equilibrium for plan x. info: residual, iterations, premium pickups, box-days waited, boxes left, nodes, sum over days of merged probability */
double rg_solve(void*v,const double*x,double tol,int maxit,double*info){ G*h=v;int T=h->T;double gap,acc[3],st,best,cost=0;int fl,since,it,tries=0;
 again: h->full=0; h->freeze=0; if(h->cold){forward(h,x,0,1,&gap,&fl,acc);backward(h,0);h->cold=0;} st=.6;best=1e99;since=0;
  for(it=1;it<=maxit;it++){if(it>8)h->freeze=1;cost=forward(h,x,0,st,&gap,&fl,acc);gap/=h->Dtot;if(gap<tol&&fl==0)break;backward(h,0);
    if(gap<best*.95){best=gap;since=0;}else if(++since>10){st*=.6;if(st<.01)st=.01;since=0;best=gap;}}
  if(h->full&&tries++<1){flush(h);goto again;}
  double sl=0;for(int t=1;t<=T;t++)sl+=h->c[t]*x[t-1];
  if(info){double pm=0;for(int a=0;a<h->start[T+1];a++)if(h->merged[h->act[a]])pm+=h->p[h->act[a]]; info[0]=gap;info[1]=it;info[2]=acc[0];info[3]=acc[1];info[4]=acc[2];info[5]=h->start[T+1];info[6]=pm;info[7]=h->full;}
  return cost+sl;}
/* replay one gate path with the graph's strategies on the TRUE backlog. dc, dg = true minus graph planner cost and owner cost;
   pen = correction for wrong odds in Theorem 1; e = largest gap between true and graph backlog on the path. All are zero on paths that are never merged */
static void replay(G*h,const double*x,const unsigned char*gate,double*dc,double*dg,double*pen,double*e){ int T=h->T,m=h->m,i=root(1,gate[1]);double b[MK]={0},N[MK]={0},r[MK],z=0,own=0,pn=0,me=0;
  for(int t=1;t<=T;t++){size_t q=(size_t)i*m;const double*VW=h->VW+q,*VU=h->VU+q,*gb=h->b+q;double B=0,y=0,er=0;
    for(int k=0;k<m;k++){r[k]=b[k]+h->d[t*m+k];N[k]+=h->d[t*m+k];}
    if(h->open[i]){double S,pi,E,rho;y=openday(m,x[t-1],h->e,h->nu,r,h->beta+q,b,&S,&pi,&E,&rho);
      for(int k=0;k<m;k++){double W=VW[k],u=h->nu*W+(1-h->nu)*(1-pi)*(W>h->g?W-rho*(W-h->g):W);if(VU[k]>u+1e-9)pn+=N[k]*(VU[k]-u);N[k]*=h->nu+(1-h->nu)*(1-pi);}}
    else for(int k=0;k<m;k++)b[k]=r[k];
    double wt=h->g*y;for(int k=0;k<m;k++){wt+=b[k]*h->w[k];B+=b[k];er+=fabs(b[k]-gb[k]);} if(t==T)wt+=B*h->g; if(er>me)me=er;
    double GB=0;for(int k=0;k<m;k++)GB+=gb[k]; z+=wt+h->lam*B-h->nc[i]; own+=wt-(h->nc[i]-h->lam*GB); if(t<T)i=gate[t+1]?h->nx1[i]:h->nx0[i];}
  *dc=z;*dg=own;*pen=pn;*e=me;}
/* certificate. n=0: every gate path; n>0: simulation with closure chance qs instead of q, reweighted (rare closures are then sampled often).
   o: 0 mean and 1 standard error of (true - graph planner cost); 2 and 3 the same for the bound on the owners' total gain;
      4 bound on the expected backlog error summed over days and 5 on the planner-cost error, both without simulation (Theorem 1); 6 largest backlog gap seen */
void rg_certify(void*v,const double*x,long n,double qs,long seed,double*o){ G*h=v;int T=h->T,m=h->m;backward(h,1);
  double g0=0,*A=calloc(h->cap,8),sA=0,cb=0; /* A = bound on the expected backlog error at the start of the day, times probability */
  for(int a=0;a<h->start[T+1];a++){int i=h->act[a],t=h->day[i];double P=h->p[i],B=0;size_t q=(size_t)i*m;for(int k=0;k<m;k++){B+=h->b[q+k];g0-=P*h->d[t*m+k]*h->VU[q+k];}g0+=P*(h->nc[i]-h->lam*B);
    double v=h->open[i]?h->nu:0,S0=P*(h->radE[i]-v*h->rad[i])/(1-v),Ae=v*A[i]+(1-v)*(A[i]<S0?A[i]:S0); sA+=Ae;cb+=Ae*(h->w[0]+h->lam+(t==T?h->g:0))+(h->open[i]?(1-v)*A[i]*h->g:0);
    if(t<T){double po=h->open[i]?1-h->q:1-h->s;for(int u=0;u<2;u++){int j=u?h->nx1[i]:h->nx0[i];if(j<0)continue;double pr=u?po:1-po,D=0;for(int k=0;k<m;k++)D+=fabs(h->b[q+k]-h->b0[(size_t)j*m+k]);A[j]+=pr*(Ae+P*D);}}}
  free(A);o[4]=sA;o[5]=cb;double a1=0,a2=0,g1=0,g2=0,mx=0,dc,dg,pn,e;unsigned char*gate=malloc(T+2);
  if(n==0){for(long w=0;w<(1L<<T);w++){double p=1;int pv=1;for(int t=1;t<=T;t++){int u=(w>>(T-t))&1;double pc=pv?h->q:h->s;p*=u?1-pc:pc;pv=u;gate[t]=u;}if(p>0){replay(h,x,gate,&dc,&dg,&pn,&e);a1+=p*dc;g1+=p*(dg+pn);if(e>mx)mx=e;}}o[0]=a1;o[1]=0;o[2]=g0+g1;o[3]=0;o[6]=mx;free(gate);return;}
  srand48(seed);if(qs<h->q)qs=h->q;for(long j=0;j<n;j++){int pv=1;double lr=1;for(int t=1;t<=T;t++){int u=drand48()>=(pv?qs:h->s);if(pv)lr*=u?(1-h->q)/(1-qs):h->q/qs;gate[t]=u;pv=u;}replay(h,x,gate,&dc,&dg,&pn,&e);dc*=lr;dg=lr*(dg+pn);a1+=dc;a2+=dc*dc;g1+=dg;g2+=dg*dg;if(e>mx)mx=e;}
  o[0]=a1/n;o[1]=sqrt(fmax(0,a2/n-o[0]*o[0])/n);o[2]=g1/n;o[3]=sqrt(fmax(0,g2/n-o[2]*o[2])/n);o[2]+=g0;o[6]=mx;free(gate);}
/* exact gain from deviating (small T): best reply to the true odds on the full tree */
static void rec(G*h,const double*x,int i,const double*bp,double P,double*Us,double*own,double*val){int m=h->m,T=h->T,t=h->day[i],open=h->open[i];double r[MK],b[MK],W[MK],pi=0,rho=0;
  for(int k=0;k<m;k++)r[k]=b[k]=bp[k]+h->d[t*m+k]; if(open){double S,E;*own+=P*h->g*openday(m,x[t-1],h->e,h->nu,r,h->beta+(size_t)i*m,b,&S,&pi,&E,&rho);}
  for(int k=0;k<m;k++){W[k]=h->w[k]+(t==T?h->g:0);*own+=P*b[k]*W[k];}
  if(t<T){double po=open?1-h->q:1-h->s,u[MK];for(int o=1;o>=0;o--){double pr=o?po:1-po;if(pr<=0)continue;rec(h,x,o?h->nx1[i]:h->nx0[i],b,P*pr,u,own,val);for(int k=0;k<m;k++)W[k]+=pr*u[k];}}
  for(int k=0;k<m;k++){Us[k]=open?h->nu*W[k]+(1-h->nu)*(1-pi)*(W[k]>h->g?W[k]-rho*(W[k]-h->g):W[k]):W[k];*val+=P*h->d[t*m+k]*Us[k];}}
double rg_exact_gain(void*v,const double*x){G*h=v;double z[MK]={0},u[MK],own=0,val=0;if(h->q<1)rec(h,x,root(1,1),z,1-h->q,u,&own,&val);if(h->q>0)rec(h,x,root(1,0),z,h->q,u,&own,&val);return own-val;}
/* pattern search on the slot plan (steps in boxes). Moves: add or drop slots on one day; shift slots between two days at most `reach` days apart */
static int trymove(G*h,double*x,int i,double di,int j,double dj,double*z,double tol,int*ev){double oi=x[i],oj=j>=0?x[j]:0,ni=oi+di,nj=oj+dj; if(ni<0||(j>=0&&nj<0))return 0;
  x[i]=ni;if(j>=0)x[j]=nj;double z2=rg_solve(h,x,tol,300,0);(*ev)++;if(z2<*z-1e-5*fabs(*z)){*z=z2;return 1;}x[i]=oi;if(j>=0)x[j]=oj;return 0;}
double rg_search(void*v,double*x,const double*steps,int ns,int reach,int maxpass,double tol,int*ev){G*h=v;int T=h->T;double z=rg_solve(h,x,tol,300,0);(*ev)++;
  for(int q=0;q<ns;q++){double st=steps[q];int mv=1,ps=0;while(mv&&ps<maxpass){mv=0;ps++;
      for(int t=0;t<T;t++){double dn=x[t]<st?x[t]:st; if(trymove(h,x,t,st,-1,0,&z,tol,ev)||(dn>0&&trymove(h,x,t,-dn,-1,0,&z,tol,ev)))mv=1;
        for(int u=t-reach;u<=t+reach;u++){if(u<0||u>=T||u==t)continue;double mvb=x[t]<st?x[t]:st;if(mvb>0&&trymove(h,x,t,-mvb,u,mvb,&z,tol,ev))mv=1;}}}}
  return z;}
/* export the graph of the last plan solved */
int rg_graph(void*v,int*day,int*open,double*p,int*c1,int*c0,int*merged,double*b){G*h=v;int n=h->start[h->T+1];if(!day)return n;int*id=malloc((size_t)h->cap*sizeof(int));for(int a=0;a<n;a++)id[h->act[a]]=a;
  for(int a=0;a<n;a++){int i=h->act[a];day[a]=h->day[i];open[a]=h->open[i];p[a]=h->p[i];merged[a]=h->merged[i];c1[a]=h->nx1[i]>=0?id[h->nx1[i]]:-1;c0[a]=h->nx0[i]>=0?id[h->nx0[i]]:-1;for(int k=0;k<h->m;k++)b[a*h->m+k]=h->b[(size_t)i*h->m+k];}free(id);return n;}
/* premium choices of the last equilibrium solved, in the node order of rg_graph */
void rg_beta(void*v,double*o){G*h=v;int n=h->start[h->T+1];for(int a=0;a<n;a++)for(int k=0;k<h->m;k++)o[a*h->m+k]=h->beta[(size_t)h->act[a]*h->m+k];}
