"""Section 6.3: how work grows. Time per pass and per evaluation, the bound's program, whole plans, and the comparison with the full history tree."""
import sys,json,time,numpy as np; from demand import *; from benchmark import GROUPS
import benchmark as B, slots, lowerbound as LB
from ports import generate
def make(T,m,J,seed): GROUPS['X']=(T,m,J); return B.instance('X',seed)
def ev(T=28,m=3,J=3,K=32):
    o=[]
    for s in range(6):
        I,z,f=make(T,m,J,s); G=DGraph(I,z,f,K); x=1.2*base_plan(I); G.solve(x); n=max(1,int(.15/max(1e-4,G.iterations*1e-5*T*K*J*m/8000))); t=time.perf_counter()
        for _ in range(n): G.solve(x)
        t=(time.perf_counter()-t)/n; o.append((G.nodes,G.iterations,1e3*t,1e3*t/G.iterations))
    return dict(zip(('nodes','iterations','ms','ms_per_pass'),map(float,np.median(o,0))))
def main(out):
    R=[]; add=lambda **k:(R.append(k),print(k,flush=True))
    for n,v in (('T',(14,28,56,112,224)),('K',(16,32,64,128,256)),('J',(1,3,5,9,17)),('m',(2,3,5,8,12))):
        for a in v: add(kind='evaluation',vary=n,value=a,**ev(**{n:a}))
    for T,m,J in ((14,3,3),(28,3,3),(56,3,3),(84,3,3),(28,3,1),(28,3,5),(28,3,9),(28,2,3),(28,5,3),(28,8,3)):
        o=[]
        for s in range(3):
            I,z,f=make(T,m,J,s); P=plan(I,z,f); g=certificate(I,P,z,f); o.append((P['sec'],P['search_sec'],P['evals'],P['lp'][0],P['lp'][2],g))
        add(kind='plan',T=T,m=m,J=J,**dict(zip(('sec','search_sec','evals','lp_rows','lp_sec','gap'),map(float,np.median(o,0)))))
    for T in (8,10,12,14,16,18,20):                       # known demand, no no-shows: full tree against merged histories
        I=generate('Sydney',(.05,.5625),1,T=T); x=1.3*I.d.sum(1); t=time.perf_counter(); F=slots.Graph(I,floor=0,L=T,M=T+1 if T<12 else 12); c=F.solve(x,1e-7); a=time.perf_counter()-t; G=DGraph(I,classes=32); t=time.perf_counter(); d=G.solve(x); b=time.perf_counter()-t
        r=dict(kind='tree',T=T,tree_nodes=2**(T+1)-2,tree_sec=a,merged_nodes=float(G.nodes),merged_sec=b,cost_error=d/c-1)
        if T<=12:
            t=time.perf_counter(); u=LB.lower_bound(I,LB.merge_graph(I,T)); r['tree_lp_sec']=time.perf_counter()-t; r['tree_bound']=u['value']; H=DGraph(I,classes=16); H.solve(u['x']); t=time.perf_counter(); w=bound(I,H.graph()); r['merged_lp_sec']=time.perf_counter()-t; r['merged_bound_loss']=1-w['value']/u['value']
        add(**r)
    json.dump(R,open(out,'w'),indent=0)
if __name__=="__main__": main(sys.argv[1])
