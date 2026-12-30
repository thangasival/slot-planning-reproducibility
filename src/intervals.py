"""Sections 4.3, 5.2 and 6.4, on the 60 general instances with 1,024 classes: how reliable the simulated gap is, and how far the simulation-free results reach.
hits_*  : share of 100 repeated simulations (20,000 histories each) in which the two-standard-error limit covers the value from 4 million histories, for cost, owners' gain and gap
exact   : group B only, cost over all 2^28 gate histories under the graph's choices
radius  : bound of Theorem 1(b) as a share of cost; spare, need: largest spare share a plan can have over the whole horizon in Eq. (14), and the share Theorem 2(b) asks for
usage: intervals.py PART PARTS out.jsonl"""
import sys,json,os,numpy as np
from benchmark import instance,GROUPS; from demand import DGraph
def exact(I,x,E):
    """expected cost over every gate history (known demand), owners following the graph's choices; backlogs are never averaged"""
    G=E.graph(); roots=np.flatnonzero(G['day']==1); op_=np.asarray(G['open']).astype(bool); a=1-I.nu
    def visit(t,node,prob,back):
        o=op_[node]; r=back+I.d[t]; pi=o*np.minimum(1,x[t]/r.sum(1)); u=r*(1-pi[:,None])*G['beta'][node,0]; rho=o*np.minimum(1,I.e/np.maximum(u.sum(1),1e-100)); y=a*u*rho[:,None]; b=r*(1-a*pi[:,None])-y; c=prob@(b@(I.w+I.lam+(I.g if t+1==I.T else 0))+I.g*y.sum(1))
        if t+1==I.T: return c
        pc=np.where(o,I.q,I.s); n1,n0=G['n1'][node,0],G['n0'][node,0]; p1,p0=prob*(1-pc),prob*pc
        if len(node)<16384: return c+visit(t+1,np.r_[n1,n0],np.r_[p1,p0],np.vstack([b,b]))
        return c+visit(t+1,n1,p1,b)+visit(t+1,n0,p0,b)
    return float(x@I.c+visit(0,roots,np.where(op_[roots],1-I.q,I.q),np.zeros((len(roots),I.m))))
def one(r):
    g,s=r['group'],r['seed']; I,z,f=instance(g,s); x=np.array(r['x']); E=DGraph(I,z,f,1024); E.solve(x); ce,eta,_,_=E.bounds(); lb=r['cost']/(1+r['plain_gap']); a=1-I.nu; D=I.d.sum(1); gap=lambda J,G:J/(lb-r['price']*(max(G,0) if I.e>0 else 0))-1
    E.certify(4000000,seed=777); J0,j0,G0,g0=E.real,E.real_se,E.gain,E.gain_se; v=[]
    for k in range(1,101): E.certify(20000,seed=k); v.append((E.real,E.real_se,E.gain,E.gain_se,gap(E.real+2*E.real_se,max(E.gain,0)+2*E.gain_se)))
    v=np.array(v); o=dict(group=g,seed=s,cost=J0,cost_se=j0,gain=G0/J0,gain_se=g0/J0,gap=gap(J0,G0),hits_cost=float((v[:,0]+2*v[:,1]>=J0).mean()),hits_gain=float((np.maximum(v[:,2],0)+2*v[:,3]>=G0).mean()),hits_gap=float((v[:,4]>=gap(J0,G0)).mean()),miss_cost=float(max(0,(J0-v[:,0]-2*v[:,1]).max())/J0),miss_gap=float(max(0,(gap(J0,G0)-v[:,4]).max())),gaps=[round(float(u),7) for u in v[:,4]],
        radius=ce/E.cost,eta=eta,spare=float((a*x.mean()-D.mean()-2*eta)/(a*x.max())),need=float(I.q/(1-I.s+I.q)))
    if g=='B': o['exact']=exact(I,x,E); E.certify(20000); o['limit']=E.real+2*E.real_se
    return o
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; R=[r for r in map(json.loads,open(os.environ.get('RESULTS','results')+'/certificates.jsonl')) if r['set']=='general']
    with open(out,'a') as o:
        for i,r in enumerate(R):
            if i%parts==part: o.write(json.dumps(one(r))+'\n'); o.flush()
