"""Section 7.7: plans made with a wrong closure chance or a wrong no-show chance, judged at the true ones (true no-show chance 5%)."""
import sys,json,numpy as np; from planners import *; from ports import *
S=1-7/16; QT=(.01,.02,.05,.10); F=(.5,.75,1.5,2.); NU=.05; NH=(.025,.075,.10)
def one(port,seed):
    G=lambda q,nu:generate(port,(q,S),seed,nu=nu); P={}
    def pl(q,nu):
        k=(round(q,5),nu)
        if k not in P: P[k]=plan(G(q,nu))['x']
        return P[k]
    for q in QT:
        I=G(q,NU); b=judge(I,pl(q,NU)).real; r=dict(port=port,seed=seed,q=q)
        for f in F: r['q x%g'%f]=judge(I,pl(f*q,NU)).real/b-1
        for n in NH: r['nu %g'%n]=judge(I,pl(q,n)).real/b-1
        r['need_first']=judge(I,need_first(I)).real/b-1; yield r
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as f:
        for i,(p,s) in enumerate([(p,s) for s in range(1,6) for p in PORTS]):
            if i%parts==part:
                for r in one(p,s): f.write(json.dumps(r)+'\n'); f.flush()
