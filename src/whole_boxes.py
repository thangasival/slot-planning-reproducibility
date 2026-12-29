"""Section 7.7: plans tested with whole boxes, slots and premium places, where every draw is random.
Owners follow the choices of the booking equilibrium for the plan (they see the gate, not the draws)."""
import sys,json,numpy as np; from planners import *; from ports import *; from slots import _L,_V,_P
_L.rg_beta.argtypes=[_V,_P]
def whole(x): c=np.round(np.cumsum(x)); return np.diff(c,prepend=0).astype(np.int64)     # whole slots, same total
def gates(I,n,rng):
    g=np.ones((I.T,n),bool); o=np.ones(n,bool); u=rng.random((I.T,n))
    for t in range(I.T): o=np.where(o,u[t]>=I.q,u[t]>=I.s); g[t]=o
    return g
def share(rng,a,n):
    """n places among the boxes in a[k], every box equally likely"""
    out=[]; rest=a.sum(0); left=np.minimum(n,rest)
    for k in range(len(a)-1):
        rest=rest-a[k]; z=rng.hypergeometric(a[k],rest,left); out.append(z); left=left-z
    return np.array(out+[left])
def simulate(I,x,g,cv,seed):
    """cost on every gate path; cv None: demand as in the model, rounded at random; 0: Poisson; >0: Poisson around a daily factor with that coefficient of variation"""
    G=Graph(I,classes=256); G.solve(x); N=G.graph(); be=np.zeros((len(N['day']),I.m)); _L.rg_beta(G.h,be.ctypes.data_as(_P))
    first=np.flatnonzero(N['day']==1); s1=first[N['open'][first]==1][0]; s0=first[N['open'][first]==0][0]; node=np.where(g[0],s1,s0)
    rng=np.random.default_rng(seed); n=g.shape[1]; X=whole(x); e=int(round(I.e)); b=np.zeros((I.m,n),np.int64); cost=np.full(n,(I.c*X).sum()); w=(I.w+I.lam)[:,None]; sg=0 if not cv else np.sqrt(np.log(1+cv*cv))
    for t in range(I.T):
        d=I.d[t][:,None]*np.ones(n)
        if cv: d=d*np.exp(rng.normal(0,sg,n)-sg*sg/2)
        r=b+(np.floor(d+rng.random((I.m,n))).astype(np.int64) if cv is None else rng.poisson(d)); o=g[t]
        s=share(rng,r,np.full(n,X[t])); y=share(rng,rng.binomial(r-s,be[node].T),np.full(n,e)); ms=rng.binomial(s,I.nu); my=rng.binomial(y,I.nu)
        b=np.where(o,r-(s-ms)-(y-my),r); cost+=(w*b).sum(0)+I.g*np.where(o,(y-my).sum(0),0)
        if t<I.T-1: node=np.where(g[t+1],N['c1'][node],N['c0'][node])
    return cost+I.g*b.sum(0)
CV=dict(whole=None,poisson=0)
def one(port,seed,q,n=20000):
    I=generate(port,(q,1-7/16),seed,nu=.05); P=dict(ours=plan(I)['x'],need_first=need_first(I),buffer=buffer(I),ignore=ignore(I)); g=gates(I,n,np.random.default_rng([7,seed])); r=dict(port=port,seed=seed,q=q)
    J={k:judge(I,x).real for k,x in P.items()}
    for v,cv in CV.items():
        C={k:simulate(I,x,g,cv,[11,seed]) for k,x in P.items()}; b=C['ours'].mean(); r[v+'_cost']=b/J['ours']-1; r[v+'_cost_se']=C['ours'].std()/n**.5/b
        for k in P:
            if k!='ours': D=C[k]-C['ours']; r[v+'_'+k]=D.mean()/b; r[v+'_'+k+'_se']=D.std()/n**.5/b
    for k in P:
        if k!='ours': r['model_'+k]=J[k]/J['ours']-1
    return r
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as f:
        for i,(p,s,q) in enumerate([(p,s,q) for s in range(1,6) for q in (.01,.02,.05,.10) for p in PORTS]):
            if i%parts==part: f.write(json.dumps(one(p,s,q))+'\n'); f.flush()
