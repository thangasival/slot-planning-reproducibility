"""Section 7.3: is the neediest-first plan wrong in its level or in its shape? Its plan times the best single factor, found on the booking equilibrium, against our plan."""
import sys,json,numpy as np; from planners import *; from ports import *
def rescale(I,x):
    S=Graph(I,classes=64); f=lambda k:S.solve(k*x,1e-6); ks=np.arange(.9,1.61,.05); k=ks[np.argmin([f(a) for a in ks])]; fine=np.arange(k-.05,k+.051,.01); return fine[np.argmin([f(a) for a in fine])]
def one(p,s,q,nu):
    I=generate(p,(q,1-7/16),s,nu=nu); x=plan(I)['x']; b=judge(I,x).real; y=need_first(I); k=rescale(I,y)
    return dict(port=p,seed=s,nu=nu,q=q,factor=float(k),need_first=judge(I,y).real/b-1,rescaled=judge(I,k*y).real/b-1,slots=x.sum()/I.d.sum(),slots_need_first=y.sum()/I.d.sum())
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as o:
        for i,(nu,q,s,p) in enumerate([(nu,q,s,p) for nu in (0.,.05) for q in (.01,.02,.05,.10) for s in range(1,6) for p in PORTS]):
            if i%parts==part: o.write(json.dumps(one(p,s,q,nu))+'\n'); o.flush()
