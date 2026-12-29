"""Second implementation, written from the model statement only (plain Python, full history tree, no graph, no C), and brute-force optimum on small cases."""
import numpy as np, itertools, time, sys
from slots import *; from lowerbound import *
def tree_equilibrium(I,x,iters=4000,tol=1e-11):
    T,m=I.T,I.m; hist=[[h for h in itertools.product((1,0),repeat=t)] for t in range(T+1)]; prob={():1.}
    for t in range(1,T+1):
        for h in hist[t]:
            prev=h[-2] if t>1 else 1; pc=I.q if prev else I.s; prob[h]=prob[h[:-1]]*(1-pc if h[-1] else pc)
    beta={h:np.zeros(m) for t in range(1,T+1) for h in hist[t]}; pi={}; rho={}; step=.5; last=1e99
    for it in range(iters):
        back={():np.zeros(m)}; cost=float(I.c@x)
        for t in range(1,T+1):
            for h in hist[t]:
                r=back[h[:-1]]+I.d[t-1]
                if h[-1]:
                    R=r.sum(); pi[h]=1. if R<=x[t-1] else x[t-1]/R; u=(1-pi[h])*r; E=float(beta[h]@u); rho[h]=1. if E<=I.e else I.e/E; y=beta[h]*u*rho[h]; came=1-I.nu; missed=I.nu*(pi[h]*r+y); b=(u-y)+missed; cost+=prob[h]*I.g*came*y.sum()
                else: b=r
                back[h]=b; cost+=prob[h]*float(b@(I.w+I.lam))+(prob[h]*I.g*b.sum() if t==T else 0)
        U={}; gap=0.
        for t in range(T,0,-1):
            for h in hist[t]:
                if t==T: W=I.w+I.g
                else: pc=I.q if h[-1] else I.s; W=I.w+(1-pc)*U[h+(1,)]+pc*U[h+(0,)]
                if h[-1]: nb=1/(1+np.exp(-np.clip((W-I.g)/I.tau,-500,500))); gap=max(gap,np.abs(nb-beta[h]).max()); beta[h]=beta[h]+step*(nb-beta[h]); got=pi[h]; pr=(1-pi[h])*nb*rho[h]; U[h]=got*I.nu*W+pr*((1-I.nu)*I.g+I.nu*W)+(1-got-pr)*W
                else: U[h]=W
        if gap<tol: break
        if gap>.98*last: step=max(.02,step*.9)
        last=gap
    return cost,gap,it
def small(r,T,e,nu=0.):
    sh=np.array([.2,.3,.5]); D=r.uniform(50,300,T); return Instance(D[:,None]*sh,[286,97,33],10,104,e*D.mean(),66,r.uniform(.02,.3),r.uniform(.3,.7),nu=nu)
if __name__=="__main__":
    NU=float(sys.argv[1]) if len(sys.argv)>1 else 0.      # largest no-show chance tried
    r=np.random.default_rng(3); worst=0; t0=time.time(); n=0
    for i in range(24):
        T=int(r.integers(4,9)); I=small(r,T,r.uniform(0,.25),nu=NU*r.uniform(.2,1)); x=I.D*r.uniform(.3,1.8,T); c,gap,it=tree_equilibrium(I,x); G=Graph(I,floor=0,L=T,M=9); z=G.solve(x,1e-10,20000); G.certify(); worst=max(worst,abs(z/c-1)); n+=1
    print('second implementation: %d random cases of 4-8 days, largest cost difference %.1e (relative), %.0fs'%(n,worst,time.time()-t0))
    gaps=[];lbs=[];t0=time.time()
    for i in range(16):
        T=4; I=small(r,T,(0,.1,.25)[i%3],nu=NU/2); G=Graph(I,floor=0,L=T,M=9); D=I.d.sum(1); grid=[np.linspace(0,1,17)*min(3*D.max(),D.sum()) for _ in range(T)]
        best=(1e99,None)
        for x in itertools.product(*grid):
            z=G.solve(np.array(x),1e-6,300,cold=False)
            if z<best[0]: best=(z,np.array(x))
        zz,xx=G.search(best[1],steps=(.2,.1,.05,.02,.01,.003,.001),reach=3,passes=30); zs,xs=min((G.search(s0,steps=(.3,.1,.03,.01,.003,.001),reach=3,passes=30) for s0 in (D,1.5*D)),key=lambda a:a[0]); G.solve(xs); o=lower_bound(I,G.graph()); gaps.append(zs/min(zz,zs)-1); lbs.append(min(zz,zs)/o['safe']-1)
    print('brute force on 16 four-day cases (83,521 plans each, then polished): search ends above the best plan by at most %.3f%%; true best plan is above the lower bound by %s %%; %.0fs'%(100*max(gaps),np.round(100*np.array(lbs),2),time.time()-t0))
