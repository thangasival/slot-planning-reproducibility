"""Test of Theorem 3(b): owners follow randomly disturbed choices on the full history tree. Their exact gain from deviating is computed, and the relaxed program must stay below the cost.
The program is also solved with the plan fixed, which is the harder test, and its value is compared with the price formula."""
import numpy as np; from accuracy_wide import Memory; from benchmark import instance; from demand import DGraph,bound
def eager_min(I):
    T=I.T; w=np.zeros((T+2,2)); e=np.zeros((T+2,2)); e[T]=1
    for t in range(T-1,0,-1):
        for o,c in ((1,I.q),(0,I.s)): w[t,o]=c*(1+w[t+1,0])+(1-c)*I.nu*(1+w[t+1,1]); e[t,o]=c*e[t+1,0]+(1-c)*I.nu*e[t+1,1]
    return [1/(1+np.exp(-np.clip((I.w*(1+w[t,1])+I.g*e[t,1]-I.g)/I.tau,-500,500))) for t in range(1,T+1)]
def tree(I,z,f,x,noise,rng):
    """cost under disturbed choices and each class's largest saving from deviating, on the full tree"""
    J=len(z); M=2*J; T=I.T; a=1-I.nu; op=np.repeat([0,1],J); xi=np.tile(z,2); fj=np.tile(f,2); n=[M**(t+1) for t in range(T)]; F=Memory(I,z,f,T); F.solve(x); lo=eager_min(I); P=[np.where(op==1,1-I.q,I.q)*fj]
    for t in range(1,T): c=np.arange(n[t]); par=c//M; po=np.where(op[par%M]==1,1-I.q,1-I.s); P.append(P[-1][par]*np.where(op[c%M]==1,po,1-po)*fj[c%M])
    cost=float(I.c@x); b=np.zeros((1,I.m)); pi,rho,be=[],[],[]; own=np.zeros(I.m)
    # equilibrium choices are recovered from a last backward pass, then disturbed: shifted, sorted by class, held above the eagerness bound
    V=None; beq=[None]*T; po_,rh_=F.odds(x)
    for t in range(T-1,-1,-1):
        c=np.arange(n[t]); o=(op[c%M]==1)[:,None]
        if t==T-1: W=np.broadcast_to(I.w+I.g,(n[t],I.m))
        else: q=np.where(op[c%M]==1,1-I.q,1-I.s)[:,None]; pr=np.where(op[None,:]==1,q,1-q)*fj[None,:]; W=I.w+np.einsum('ij,ijk->ik',pr,V.reshape(n[t],M,I.m))
        k=1/(1+np.exp(-np.clip((W-I.g)/I.tau,-500,500))); beq[t]=k; V=np.where(o,I.nu*W+a*(1-po_[t])[:,None]*(W-rh_[t][:,None]*k*(W-I.g)),W)
    for t in range(T):
        c=np.arange(n[t]); o=op[c%M]==1; B=np.clip(beq[t]+noise*rng.uniform(-1,1,beq[t].shape),0,1); B=np.maximum(-np.sort(-B,1),lo[t]); r=b[c//M]+I.d[t]*xi[c%M][:,None]; R=r.sum(1); p=np.where(o,np.minimum(1,x[t]/np.maximum(R,1e-300)),0); E=(B*r).sum(1)*(1-p); h=np.where(o,np.minimum(1,I.e/np.maximum(E,1e-300)),0)
        y=(h*(1-p))[:,None]*B*r*o[:,None]; b=r-a*(p[:,None]*r+y); pi.append(p); rho.append(h); end=I.g*(t==T-1); own+=P[t]@(b*(I.w+end)+I.g*a*y); cost+=P[t]@((b*(I.w+I.lam+end)).sum(1)+I.g*a*y.sum(1))
    V=None; best=np.zeros(I.m)
    for t in range(T-1,-1,-1):
        c=np.arange(n[t]); o=(op[c%M]==1)[:,None]
        if t==T-1: W=np.broadcast_to(I.w+I.g,(n[t],I.m))
        else: q=np.where(op[c%M]==1,1-I.q,1-I.s)[:,None]; pr=np.where(op[None,:]==1,q,1-q)*fj[None,:]; W=I.w+np.einsum('ij,ijk->ik',pr,V.reshape(n[t],M,I.m))
        V=np.where(o,I.nu*W+a*(1-pi[t])[:,None]*(W-rho[t][:,None]*np.maximum(0,W-I.g)),W); best+=(P[t][:,None]*V*xi[c%M][:,None]*I.d[t]).sum(0)
    return cost,own-best
if __name__=='__main__':
    rng=np.random.default_rng(5); N=bad=badf=badp=need=0; close=9.; G=[]
    for s in range(60):
        for g in 'ACD':
            I,z,f=instance(g,1000+s,4); I=I.but(tau=float(min(I.tau,np.min(-np.diff(I.w))/.2785))); x=I.d.sum(1)*rng.uniform(.6,1.8,4); H=DGraph(I,z,f,int(rng.choice([4,16,64]))); H.solve(x*rng.uniform(.8,1.2)); graph=H.graph()
            for noise in (0,.1,.5,1.):
                c,gain=tree(I,z,f,x,noise,rng); assert gain.min()>-1e-6*c; d=max(0,float(gain.max())); o0=bound(I,graph,plan=x); o=bound(I,graph,plan=x,slack=d); u=bound(I,graph,slack=d)
                N+=1; bad+=u['value']>c*(1+1e-6); badf+=o['value']>c*(1+1e-6); need+=o0['value']>c*(1+1e-6); badp+=o['value']<o0['safe']-o0['price']*d-1e-6*c; close=min(close,c/o['value']-1); G.append(d/c)
    print('Theorem 3(b): %d cases, owners save up to %.1f%% of cost by deviating; relaxed bound above the cost in %d (plan free) and %d (plan fixed); smallest margin %.3f%%; price formula violated in %d; bound of part (a) above the cost in %d'%(N,100*max(G),bad,badf,100*close,badp,need))
