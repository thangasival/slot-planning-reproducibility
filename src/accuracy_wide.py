"""Section 6.4 and Figure 2: merging by backlog class against remembering the last days, on many cases and at equal run time.
part 1  known demand, 28 days: 60 port cases (10 demand patterns, 3 no-show chances, 2 closure chances) and 10 general instances; error = graph's cost against simulated true histories
part 2  uncertain demand, 7 days, 3 demand levels: 20 general instances; error = graph's cost against the equilibrium on the full tree (335,922 nodes)
usage: accuracy_wide.py out.jsonl   (reads the plans in results/certificates.jsonl)"""
import sys,json,time,os,numpy as np
from planners import Graph; from ports import generate; from benchmark import instance; from demand import DGraph,base_plan,factor
class Memory:
    """Equilibrium on the graph whose nodes are (day, last L pairs of gate state and demand level). L >= T is the full tree. Plain numpy, for J >= 1 demand levels."""
    def __init__(self,I,z,f,L): self.I,self.z,self.f,self.L=I,np.asarray(z),np.asarray(f),L; self.J=len(z); self.M=2*self.J; self.start=.5
    def solve(self,x,tol=1e-9,maxit=3000):
        I,J,M,L,T=self.I,self.J,self.M,self.L,self.I.T; a=1-I.nu; lev=[min(t+1,L) for t in range(T)]; n=[M**l for l in lev]; self.nodes=sum(n)
        op=np.repeat([0,1],J); xi=np.tile(self.z,2); fj=np.tile(self.f,2); P=[]; kid=[]
        for t in range(T):
            c=np.arange(n[t])%M; po=np.where(op[c]==1,1-I.q,1-I.s)[:,None]; pr=np.where(op[None,:]==1,po,1-po)*fj[None,:]
            if t==0: P.append(np.where(op==1,1-I.q,I.q)*fj)
            if t<T-1: k=(np.arange(n[t])[:,None]*M+np.arange(M)[None,:])%n[t+1]; kid.append((k,pr)); P.append(np.bincount(k.ravel(),(P[t][:,None]*pr).ravel(),n[t+1]))
        be=[np.full((n[t],I.m),self.start) for t in range(T)]; step=1.; last=9.
        for it in range(maxit):
            cost=float(I.c@x); pi,rho=[],[]; b0=np.zeros((n[0],I.m))
            for t in range(T):
                c=np.arange(n[t])%M; o=op[c]==1; r=b0+I.d[t][None,:]*xi[c][:,None]; R=r.sum(1); p=np.where(o,np.minimum(1,x[t]/np.maximum(R,1e-300)),0); E=(be[t]*r).sum(1)*(1-p); h=np.where(o,np.minimum(1,I.e/np.maximum(E,1e-300)),0)
                y=(h*(1-p))[:,None]*be[t]*r*o[:,None]; b=r-a*(p[:,None]*r+y); pi.append(p); rho.append(h); cost+=P[t]@((b*(I.w+I.lam)).sum(1)+I.g*a*y.sum(1)+(I.g*b.sum(1) if t==T-1 else 0))
                if t<T-1: k,pr=kid[t]; w=(P[t][:,None]*pr); b0=np.stack([np.bincount(k.ravel(),(w*b[:,[q]]).ravel(),n[t+1]) for q in range(I.m)],1)/np.maximum(P[t+1],1e-300)[:,None]
            gap=0.; U=None
            for t in range(T-1,-1,-1):
                W=np.broadcast_to(I.w+I.g,(n[t],I.m)) if t==T-1 else I.w+np.einsum('ij,ijk->ik',kid[t][1],U[kid[t][0]])
                nb=1/(1+np.exp(-np.clip((W-I.g)/I.tau,-500,500))); o=(op[np.arange(n[t])%M]==1)[:,None]; gap=max(gap,float((np.abs(nb-be[t])*o).max())); be[t]=be[t]+step*(nb-be[t]); U=np.where(o,I.nu*W+a*(1-pi[t])[:,None]*(W-rho[t][:,None]*be[t]*(W-I.g)),W)
            if gap<tol: break
            if gap>.98*last: step=max(.02,step*.9)
            last=gap
        self.be=be; self.cost,self.gap,self.it,self.pi,self.rho=cost,gap,it,pi,rho; return cost
    def odds(self,x): return self.pi,self.rho
def main(out):
    C=[json.loads(l) for l in open(os.environ.get('RESULTS','results')+'/certificates.jsonl')]; o=open(out,'w'); w=lambda **r:(o.write(json.dumps(r)+'\n'),o.flush())
    for r in C:
        if not((r['set']=='known' and r['q'] in(.02,.10) and r['seed']<=5) or (r['set']=='general' and r['group']=='B')): continue
        if r['set']=='known': I=generate(r['port'],(r['q'],1-7/16),r['seed'],nu=r['nu']) if r['nu'] else generate(r['port'],(r['q'],1-7/16),r['seed']); case='port'
        else: I=instance('B',r['seed'])[0]; case='general'
        x=np.array(r['x'])
        for kind,v in [('memory',l) for l in (4,6,8,10,12)]+[('classes',k) for k in (8,16,32,64,128,256)]:
            A=Graph(I,floor=0,L=v,M=v,bylast=True) if kind=='memory' else Graph(I,classes=v); A.solve(x); s=[]
            for _ in range(3): t=time.perf_counter(); A.solve(x); s.append(time.perf_counter()-t)
            A.certify(20000); w(part=1,case=case,port=r.get('port'),seed=r['seed'],q=I.q,nu=I.nu,kind=kind,value=v,states=int(A.nodes),ms=1000*min(s),error=100*abs(A.cost/A.real-1),se=100*A.real_se/A.real,gain=100*A.gain/A.real)
    for g in 'AC':
        for seed in range(10):
            I,z,f=instance(g,seed,7); G=DGraph(I,z,f,64); x0=base_plan(I); x=x0*factor(G,x0); F=Memory(I,z,f,7); ref=F.solve(x)
            for kind,v in [('memory',l) for l in (1,2,3,4,5)]+[('classes',k) for k in (8,16,32,64,128,256)]:
                A=Memory(I,z,f,v) if kind=='memory' else DGraph(I,z,f,v); c=A.solve(x); w(part=2,case=g,seed=seed,q=I.q,nu=I.nu,kind=kind,value=v,states=int(A.nodes),error=100*abs(c/ref-1),residual=F.gap)
if __name__=='__main__': main(sys.argv[1])
