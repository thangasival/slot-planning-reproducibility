"""Section 6.4: the cost of our plans when owners follow the merged graph's choices against the cost at the exact equilibrium of Eq. (6).
60 general instances cut to 7 days (group B, known demand: 16 days), where the equilibrium on the full tree of histories can be solved. It is solved from three starting points.
usage: response.py PART PARTS out.jsonl"""
import sys,json,numpy as np
from benchmark import instance,GROUPS; from demand import plan,DGraph; from accuracy_wide import Memory
def one(g,s):
    T=16 if g=='B' else 7; I,z,f=instance(g,s,T); x=plan(I,z,f)['x']; E=DGraph(I,z,f,1024); E.solve(x); E.certify(400000); o=[]
    for b in (0.,.5,1.): m=Memory(I,z,f,T); m.start=b; m.solve(x,1e-10,6000); o.append(m)
    c=o[1].cost; return dict(group=g,seed=s,T=T,nodes=int(o[1].nodes),graph_choices=E.real/c-1,se=E.real_se/c,gain=E.gain/c,starts_cost=max(abs(m.cost/c-1) for m in o),starts_choice=float(max(np.abs(a-b).max() for m in o for a,b in zip(m.be,o[1].be))),residual=max(m.gap for m in o))
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as o:
        for i,(s,g) in enumerate([(s,g) for s in range(10) for g in GROUPS]):
            if i%parts==part: o.write(json.dumps(one(g,s))+'\n'); o.flush()
