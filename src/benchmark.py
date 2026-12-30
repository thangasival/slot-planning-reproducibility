"""General benchmark (Sections 6.1 and 6.2): instances that do not come from ports, and slot-planning algorithms compared at the same number of plan evaluations."""
import sys,json,time,numpy as np; from demand import *
from scipy.optimize import minimize,differential_evolution
#            days classes demand outcomes
GROUPS={'A':(14,2,3),'B':(28,3,1),'C':(28,3,3),'D':(28,5,3),'E':(28,8,3),'F':(56,3,3)}
def instance(group,seed,T=None):
    """one random instance: costs in units of the premium price g = 100, mean daily demand 100"""
    T0,m,J=GROUPS[group]; T=T or T0; r=np.random.default_rng([ord(group),seed]); t=np.arange(T); kind=seed%3
    D=r.uniform(.4,1.6,T) if kind==0 else (1+r.uniform(.3,.8)*np.sin(2*np.pi*(t/r.integers(5,10)+r.random()))) if kind==1 else np.where(r.random(T)<.2,3.,.5)*r.uniform(.8,1.2,T)   # irregular, periodic, spiky
    D=100*D/D.mean(); h=r.dirichlet(np.full(m,3.))*.8+.2/m; w=np.sort(100*np.exp(r.uniform(np.log(.1),np.log(4),m)))[::-1]
    for k in range(m-2,-1,-1): w[k]=max(w[k],w[k+1]+1.)
    q=np.exp(r.uniform(np.log(.005),np.log(.15))); I=Instance(D[:,None]*h,w,r.uniform(0,30),100.,r.uniform(0,30),r.uniform(20,120),q,r.uniform(0,.8),nu=r.uniform(0,.2)); return (I,)+lognormal(r.uniform(.1,.5) if J>1 else 0,J)
class Budget(Exception): pass
def rivals(I,z,f,x0,B,seed,only=None):
    """standard algorithms, each with its own graph, all from the same start and stopped after at most B evaluations (L-BFGS-B often ends earlier by itself). Returns plan, seconds, evaluations"""
    D=I.D; up=max(4*I.d.sum(1).max(),2*x0.max())
    def run(alg):
        best=[1e99,None]; n=[0]; G=DGraph(I,z,f,32)
        def F(x):
            if n[0]>=B: raise Budget
            n[0]+=1; x=np.clip(np.asarray(x,float),0,up); c=G.solve(x,1e-5,300,cold=False)
            if c<best[0]: best[0]=c; best[1]=x.copy()
            return c
        t=time.time()
        try: alg(F)
        except Budget: pass
        return best[1],time.time()-t,n[0]
    def nm(F):
        while True: minimize(F,x0,method='Nelder-Mead',options=dict(maxfev=10**9,maxiter=10**9,adaptive=True,initial_simplex=np.vstack([x0]+[x0+.2*D*e for e in np.eye(I.T)]),xatol=1e-3*D,fatol=1e-4)); break
    def bfgs(F): minimize(F,x0,method='L-BFGS-B',bounds=[(0,up)]*I.T,options=dict(maxfun=10**9,maxiter=10**6,eps=.01*D))
    def powell(F): minimize(F,x0,method='Powell',bounds=[(0,up)]*I.T,options=dict(maxfev=10**9,maxiter=10**6,xtol=1e-3,ftol=1e-7))
    def de(F): P=np.clip(x0+.2*D*np.random.default_rng(seed).normal(size=(2*I.T,I.T)),0,up); P[0]=x0; differential_evolution(F,[(0,up)]*I.T,init=P,maxiter=10**6,tol=0,polish=False,seed=seed)
    def es(F):
        import cma; s=cma.CMAEvolutionStrategy(x0,.15*D,dict(seed=seed+1,verbose=-9,bounds=[0,up],maxfevals=10**9,maxiter=10**9,tolfun=0,tolx=0,tolfunhist=0,tolstagnation=10**9))
        while True: X=s.ask(); s.tell(X,[F(x) for x in X])
    A=dict(nelder_mead=nm,lbfgsb=bfgs,powell=powell,diff_evolution=de,cma_es=es); return {k:run(a) for k,a in A.items() if not only or k in only}
def one(group,seed):
    I,z,f=instance(group,seed); P=plan(I,z,f); J=lambda x:judge(I,x,z,f); E=J(P['x']); b=E.real; G=DGraph(I,z,f,32); x0=base_plan(I); k=factor(G,x0); B=P['evals']
    r=dict(group=group,seed=seed,T=I.T,m=I.m,J=len(z),q=I.q,cost=b,gap=b/P['lb']-1,gain=E.gain/b,evals=B,sec=P['sec'],search_sec=P['search_sec'],lp_rows=P['lp'][0],lp_cols=P['lp'][1],lp_sec=P['lp'][2],start=J(k*x0).real/b-1,no_closures=J(x0).real/b-1)
    t=time.time(); y=neediest(I,z,f); r['neediest']=J(y).real/b-1; r['neediest_scaled']=J(factor(G,y)*y).real/b-1; r['neediest_sec']=time.time()-t
    for a,(x,s,n) in rivals(I,z,f,k*x0,B,seed).items(): r[a]=J(x).real/b-1; r[a+'_sec']=s; r[a+'_evals']=n
    return r
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as o:
        for i,(s,g) in enumerate([(s,g) for s in range(10) for g in GROUPS]):
            if i%parts==part: o.write(json.dumps(one(g,s))+'\n'); o.flush()
