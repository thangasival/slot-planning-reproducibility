"""Section 7.5: planning under uncertain demand on the port instances. Every plan is judged with random demand and closures, and again outside the model
(whole boxes, continuous demand noise). Plans that ignore part of the problem may use their own best factor, found with the solver."""
import sys,json,time,numpy as np; from demand import *; from ports import generate,PORTS; import planners as old
from whole_boxes import whole,gates,share
def outside(I,x,z,g,cv,seed):
    """mean cost with whole boxes and continuous lognormal noise; owners act on the graph node that matches the gate and the slice of demand seen"""
    G=DGraph(I,z,np.full(len(z),1/len(z)),64); G.solve(x); A=G.graph(); first=np.flatnonzero(A['day']==1); s1=first[A['open'][first]==1][0]; s0=first[A['open'][first]==0][0]; nd=np.where(g[0],s1,s0)
    rng=np.random.default_rng(seed); n=g.shape[1]; X=whole(x); e=int(round(I.e)); b=np.zeros((I.m,n),np.int64); cost=np.full(n,(I.c*X).sum()); w=(I.w+I.lam)[:,None]; sg=np.sqrt(np.log(1+cv*cv)); J=len(z)
    for t in range(I.T):
        u=rng.normal(size=n); j=np.minimum((norm.cdf(u)*J).astype(int),J-1); r=b+rng.poisson(I.d[t][:,None]*np.exp(sg*u-sg*sg/2)); o=g[t]
        s=share(rng,r,np.full(n,X[t])); y=share(rng,rng.binomial(r-s,A['beta'][nd,j].T),np.full(n,e)); ms=rng.binomial(s,I.nu); my=rng.binomial(y,I.nu); b=np.where(o,r-(s-ms)-(y-my),r); cost+=(w*b).sum(0)+I.g*np.where(o,(y-my).sum(0),0)
        if t<I.T-1: nd=np.where(g[t+1],A['n1'][nd,j],A['n0'][nd,j])
    return cost+I.g*b.sum(0)
def one(port,seed,q,cv,J=5,n=20000):
    I=generate(port,(q,1-7/16),seed,nu=.05); z,f=lognormal(cv,J); G=DGraph(I,z,f,32); P=plan(I,z,f); X=dict(ours=P['x']); r=dict(port=port,seed=seed,q=q,cv=cv,gap=0,evals=P['evals'],sec=P['sec'],lp_sec=P['lp'][2],lp_rows=P['lp'][0])
    X['known']=old.plan(I)['x']; X['neediest']=neediest(I,z,f); X['simple']=base_plan(I)
    for k in ('known','neediest','simple'): a=factor(G,X[k]); r['factor_'+k]=float(a); X[k+'_scaled']=a*X[k]
    E={k:judge(I,x,z,f) for k,x in X.items()}; b=E['ours'].real; r.update(cost=b,gap=b/P['lb']-1,gain=E['ours'].gain/b,slots=X['ours'].sum()/I.d.sum(),slots_known=X['known'].sum()/I.d.sum())
    g=gates(I,n,np.random.default_rng([21,seed])); S={k:outside(I,x,z,g,cv,[22,seed]) for k,x in X.items()}; m=S['ours'].mean(); r['outside_cost']=m/b-1
    for k in X:
        if k!='ours': r[k]=E[k].real/b-1; r['outside_'+k]=S[k].mean()/m-1; r['outside_'+k+'_se']=(S[k]-S['ours']).std()/n**.5/m
    return r
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as o:
        for i,(s,cv,q,p) in enumerate([(s,cv,q,p) for s in range(1,6) for cv in (.2,.4) for q in (.01,.02,.05,.10) for p in PORTS]):
            if i%parts==part: o.write(json.dumps(one(p,s,q,cv))+'\n'); o.flush()
