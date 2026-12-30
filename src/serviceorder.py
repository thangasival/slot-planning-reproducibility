"""Section 6.2, Table 8: why the neediest-first program loses. Three differences between that program and first-come booking are changed one at a time.
part order    owners choose premium themselves in both cases; only who gets the slots differs: a share phi goes to the most urgent requests first (phi = 1: all)
part merge    the program with central control on the full tree of histories against the program on merged histories (10 days, known demand)
usage: serviceorder.py PART PARTS out.jsonl"""
import ctypes as C,sys,json,os,numpy as np
from benchmark import *
from demand import _p,_a,_P
_O=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'orderedslots.so')); _D=C.c_double; _V=C.c_void_p
_O.so_new.restype=_V; _O.so_new.argtypes=[C.c_int]*4+[_D]*8+[_P]*5; _O.so_free.argtypes=[_V]; _O.so_cold.argtypes=[_V]; _O.so_variant.argtypes=[_V,_D,C.c_int]; _O.so_solve.restype=_D; _O.so_solve.argtypes=[_V,_P,_D,C.c_int,_P]; _O.so_search.restype=_D; _O.so_search.argtypes=[_V,_P,_P,C.c_int,C.c_int,C.c_int,_D]
class Order:
    """equilibrium when a share phi of the slots goes to the most urgent requests first"""
    def __init__(self,I,z,f,phi,classes=32,end=None,gain=0): self.I=I; z,f=_a(z),_a(f); self.h=_O.so_new(I.T,I.m,classes,len(z),I.q,I.s,I.nu,I.lam,I.g,I.e,I.tau,phi,_p(I.w),_p(I.c),_p(I.d),_p(z),_p(f)); _O.so_variant(self.h,I.g if end is None else end,gain); _O.so_cold(self.h)
    def __del__(self): _O.so_free(self.h)
    def solve(self,x,tol=1e-7,maxit=5000,cold=True):
        if cold: _O.so_cold(self.h)
        x=_a(x).copy(); r=np.zeros(1); c=_O.so_solve(self.h,_p(x),tol,maxit,_p(r)); self.residual=float(r[0]); return c
    def search(self,x,steps,reach=0): x=_a(x).copy(); s=_a(np.array(steps)*self.I.D); _O.so_cold(self.h); c=_O.so_search(self.h,_p(x),_p(s),len(s),reach,6,1e-5); return c,x
def best(I,z,f,phi,starts,**kw):
    G=Order(I,z,f,phi,**kw); r=min((G.search(s,(.2,.07,.02)) for s in starts),key=lambda a:a[0]); return G.search(r[1],(.03,.01,.004),2)[1]
def order(g,s):
    R=os.environ.get('RESULTS','results'); x=next(np.array(r['x']) for r in map(json.loads,open(R+'/certificates.jsonl')) if r['set']=='general' and r['group']==g and r['seed']==s)
    I,z,f=instance(g,s); y=neediest(I,z,f); G=DGraph(I,z,f,32); fc=lambda v:judge(I,v,z,f).real; b=fc(x); r=dict(part='order',group=g,seed=s,slots=float(x.sum()/I.d.sum()),neediest=fc(y)/b-1,neediest_slots=float(y.sum()/I.d.sum()),phi={})
    x0=base_plan(I); x0=x0*factor(G,x0)
    for phi in (.25,.5,1.):
        v=best(I,z,f,phi,[x,y,x0]); E=Order(I,z,f,phi,128); c=E.solve(v); o=dict(under_first_come=fc(v)/b-1,scaled=fc(factor(G,v)*v)/b-1,slots=float(v.sum()/I.d.sum()),residual=E.residual,ours=E.solve(x)/c-1,neediest=E.solve(y)/c-1); r['phi'][str(phi)]=o
    return r
def merge(g,s,T=10):
    from lowerbound import merge_graph
    I,_,_=instance(g,s,T); one=np.ones(1); G=merge_graph(I,T); J=lambda a:np.repeat(np.asarray(a)[:,None],1,1); F=dict(day=G['day'],open=G['open'],p=G['p'],n1=J(G['c1']),n0=J(G['c0']),z=one,f=one)
    full=bound(I,F,cuts=False)['x']; merged=neediest(I,one,one); mine=plan(I)['x']; c=[judge(I,v,one,one,1024).real for v in (mine,full,merged)]; return dict(part='merge',group=g,seed=s,T=T,full=c[1]/c[0]-1,merged=c[2]/c[0]-1)
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as o:
        for i,(h,s,g) in enumerate([(h,s,g) for h in (merge,order) for s in range(10) for g in GROUPS]):
            if i%parts==part: o.write(json.dumps(h(g,s))+'\n'); o.flush()
