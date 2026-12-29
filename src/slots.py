"""Python side of the slot planner: instances, the reset-graph solver and its certificate."""
import ctypes as C, numpy as np, os
_L=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'resetgraph.so')); _P=C.POINTER(C.c_double); _I=C.POINTER(C.c_int); _V=C.c_void_p; _D=C.c_double
_L.rg_new.restype=_V; _L.rg_new.argtypes=[C.c_int]*4+[_D,C.c_int]+[_D]*7+[_P]*3
_L.rg_solve.restype=_D; _L.rg_solve.argtypes=[_V,_P,_D,C.c_int,_P]
_L.rg_certify.argtypes=[_V,_P,C.c_long,_D,C.c_long,_P]; _L.rg_exact_gain.restype=_D; _L.rg_exact_gain.argtypes=[_V,_P]
_L.rg_search.restype=_D; _L.rg_search.argtypes=[_V,_P,_P,C.c_int,C.c_int,C.c_int,_D,_I]
_L.rg_graph.restype=C.c_int; _L.rg_graph.argtypes=[_V,_I,_I,_P,_I,_I,_I,_P]
_L.rg_free.argtypes=[_V]; _L.rg_cold.argtypes=[_V]; _L.rg_bylast.argtypes=[_V,C.c_int]
def _a(x): return np.ascontiguousarray(x,dtype=float)
def _p(x): return x.ctypes.data_as(_P)
class Instance:
    """d[t,k] boxes ready per day and class; w[k] waiting cost per day, most urgent class first; lam terminal cost per box-day; g premium price
    (also the cost of a box left at the end); e premium pickups per open day; c slot cost per day; q, s closure chances;
    nu chance that a granted pickup is missed; tau smoothing (default 2% of g)."""
    def __init__(self,d,w,lam,g,e,c,q,s,tau=None,nu=0.):
        self.d=_a(d); self.T,self.m=self.d.shape; self.w=_a(w); self.lam,self.g,self.e,self.q,self.s,self.nu=map(float,(lam,g,e,q,s,nu)); self.c=_a(np.broadcast_to(c,(self.T,))); self.tau=.02*self.g if tau is None else float(tau)
        self.D=self.d.sum()/self.T; assert all(self.w[k]-self.w[k+1]>=.2785*self.tau for k in range(self.m-1)),'classes must differ by at least 0.2785*tau per day (Lemma 1)'
    def but(self,**kw):
        a=dict(d=self.d,w=self.w,lam=self.lam,g=self.g,e=self.e,c=self.c,q=self.q,s=self.s,tau=self.tau,nu=self.nu); a.update(kw); return Instance(**a)
class Graph:
    """Reset graph for one instance. A history stays exact while its probability is at least `floor` and it is at most `L` days past its last reset;
    rarer histories are merged by gate state and backlog size. Graph(I,classes=64) is the standard use.
    bylast=True merges by the last M gate states instead; Graph(I,floor=0,L=8,M=8,bylast=True) is pure 8-day memory."""
    def __init__(self,I,classes=64,floor=1.,L=None,M=None,cap=None,bylast=False):
        self.I=I; self.M=min(M,I.T) if bylast else int(round(np.log2(classes)))+1; L=I.T if L is None else L
        if cap is None: cap=int(min(4e6,4*((2<<min(L,I.T,24)) if floor<=0 else min(I.T/floor,2<<min(I.T,24)))+4*(I.T<<self.M)+1000))
        self.h=_L.rg_new(I.T,I.m,self.M,L,floor,cap,I.q,I.s,I.nu,I.lam,I.g,I.e,I.tau,_p(I.w),_p(I.c),_p(I.d))
        if bylast: _L.rg_bylast(self.h,1)
    def __del__(self):
        if getattr(self,'h',None): _L.rg_free(self.h)
    def solve(self,x,tol=1e-7,maxit=5000,cold=True):
        if cold: _L.rg_cold(self.h)
        self.x=_a(x).copy(); i=np.zeros(8); self.cost=_L.rg_solve(self.h,_p(self.x),tol,maxit,_p(i)); self.residual,self.iterations,self.premium,self.boxdays,self.left,self.nodes,self.mergedprob,self.full=i; return self.cost
    def certify(self,n=0,seed=1,qs=.15):
        """Realised cost of the graph's strategies on true histories, and a bound on what owners could gain in total by deviating (Theorem 1).
        n=0 runs every gate path; n>0 simulates with closures made more likely and reweighted. boxerr and costerr are bounds that need no simulation."""
        o=np.zeros(7); _L.rg_certify(self.h,_p(self.x),n,qs,seed,_p(o)); self.real=self.cost+o[0]; self.real_se=o[1]; self.gain=o[2]; self.gain_se=o[3]; self.boxerr,self.costerr,self.maxgap=o[4:7]; return self.real,self.gain
    def exact_gain(self): return _L.rg_exact_gain(self.h,_p(self.x))
    def search(self,x,steps=(.3,.1,.03,.01),reach=3,passes=6,tol=1e-5):
        x=_a(x).copy(); ev=C.c_int(0); st=_a(np.array(steps)*self.I.D); _L.rg_cold(self.h); z=_L.rg_search(self.h,_p(x),_p(st),len(st),reach,passes,tol,C.byref(ev)); self.evals=ev.value; return z,x
    def graph(self):
        n=_L.rg_graph(self.h,None,None,None,None,None,None,None); i=lambda:np.zeros(n,np.int32); q=lambda z:z.ctypes.data_as(_I); r=dict(day=i(),open=i(),p=np.zeros(n),c1=i(),c0=i(),merged=i(),b=np.zeros((n,self.I.m)))
        _L.rg_graph(self.h,q(r['day']),q(r['open']),_p(r['p']),q(r['c1']),q(r['c0']),q(r['merged']),_p(r['b'])); return r
