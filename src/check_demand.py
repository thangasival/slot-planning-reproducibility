"""Checks of the solver and bound with random demand: a second implementation on the full history tree, and the lower bound against random plans on graphs built for other plans."""
import itertools,time,numpy as np; from demand import *; from check_independent import small
from benchmark import instance,GROUPS
def tree(I,x,z,f,iters=5000):
    T,m,J=I.T,I.m,len(z); S=[(o,j) for o in(1,0) for j in range(J)]; H=[list(itertools.product(S,repeat=t)) for t in range(T+1)]; P={():1.}
    for t in range(1,T+1):
        for h in H[t]: pv=h[-2][0] if t>1 else 1; pc=I.q if pv else I.s; o,j=h[-1]; P[h]=P[h[:-1]]*(1-pc if o else pc)*f[j]
    be={h:np.zeros(m) for t in range(1,T+1) for h in H[t]}; pi={};rho={}; step=.5; last=9e9
    for it in range(iters):
        bk={():np.zeros(m)}; cost=float(I.c@x)
        for t in range(1,T+1):
            for h in H[t]:
                o,j=h[-1]; r=bk[h[:-1]]+I.d[t-1]*z[j]
                if o:
                    R=r.sum(); pi[h]=min(1,x[t-1]/R); u=(1-pi[h])*r; E=be[h]@u; rho[h]=1 if E<=I.e else I.e/E; y=be[h]*u*rho[h]; b=u-y+I.nu*(pi[h]*r+y); cost+=P[h]*I.g*(1-I.nu)*y.sum()
                else: b=r
                bk[h]=b; cost+=P[h]*(b@(I.w+I.lam)+(I.g*b.sum() if t==T else 0))
        U={}; gap=0
        for t in range(T,0,-1):
            for h in H[t]:
                o=h[-1][0]; pc=I.q if o else I.s
                W=I.w+(I.g if t==T else sum(((1-pc) if s[0] else pc)*f[s[1]]*U[h+(s,)] for s in S))
                if o: nb=1/(1+np.exp(-np.clip((W-I.g)/I.tau,-500,500))); gap=max(gap,abs(nb-be[h]).max()); be[h]=be[h]+step*(nb-be[h]); pr=(1-pi[h])*nb*rho[h]; U[h]=pi[h]*I.nu*W+pr*((1-I.nu)*I.g+I.nu*W)+(1-pi[h]-pr)*W
                else: U[h]=W
        if gap<1e-10: break
        if gap>.98*last: step=max(.02,step*.9)
        last=gap
    return cost
if __name__=="__main__":
    r=np.random.default_rng(5); w=0
    for i in range(12):
        T=int(r.integers(3,5)); I=small(r,T,r.uniform(0,.25),nu=r.uniform(0,.2)); z,f=lognormal(r.uniform(.1,.5),2); x=I.D*r.uniform(.4,1.6,T); c=tree(I,x,z,f); G=DGraph(I,z,f,1<<20); g=G.solve(x,1e-10,20000); w=max(w,abs(g/c-1))
    print('second implementation, random demand: 12 cases of 3-4 days, largest cost difference %.1e (relative)'%w)
    t0=time.time(); v=0; M=[]
    for i in range(240):
        I,z,f=instance(list(GROUPS)[i%len(GROUPS)],1000+i,T=int(r.integers(5,11))); D=I.d.sum(1); x=D*r.uniform(.2,2,I.T); y=D*r.uniform(.5,1.8,I.T); G=DGraph(I,z,f,2048); c=G.solve(x,1e-9,20000); G.certify(20000,qs=.3)
        H=DGraph(I,z,f,int(2**r.integers(2,5))); H.solve(y); gr=H.graph() if i%3 else gate_graph(I,z,f,int(r.integers(1,5))); o=bound(I,gr,plan=x); M.append(c/o['safe']-1); v+=o['safe']>c*(1+1e-4)
    print('lower bound with random demand: 240 random plans, %d violations, smallest margin %.2e, median %.1f%%, %.0fs'%(v,min(M),100*np.median(M),time.time()-t0))
