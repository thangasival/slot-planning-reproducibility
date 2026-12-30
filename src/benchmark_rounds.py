"""Neediest-first program on the general benchmark: the round it would choose itself against the best round in hindsight (up to eight rounds)."""
import sys,json,os,numpy as np; from benchmark import *
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; C={(r['group'],r['seed']):r['cost'] for r in map(json.loads,open(os.environ.get('RESULTS','results')+'/benchmark.jsonl'))}
    with open(out,'a') as o:
        for i,(s,g_) in enumerate([(s,g) for s in range(10) for g in GROUPS]):
            if i%parts!=part: continue
            I,z,f=instance(g_,s); g=gate_graph(I,z,f,4); X,V=[],[]
            for k in range(8):
                x=bound(I,g,cuts=False)['x']; H=DGraph(I,z,f,16); H.solve(x); g=H.graph(); X.append(x); V.append(bound(I,g,cuts=False,plan=x)['value'])
                if k>1 and np.abs(X[-1]-X[-2]).max()<2e-3*I.D: break
            c=C[g_,s]; L=[judge(I,x,z,f).real/c-1 for x in X]; o.write(json.dumps(dict(group=g_,seed=s,rounds=len(X),own=L[int(np.argmin(V))],hindsight=min(L),last=L[-1],slots=[float(x.sum()/I.d.sum()) for x in X]))+'\n'); o.flush()
