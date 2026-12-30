"""The planner proposed here and four ways of planning that ignore something. Every plan is judged the same way: first-come booking, closures revealed day by day."""
import ctypes as C, numpy as np, os, time
from slots import *; from lowerbound import *
_F=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'foresight.so')); _P=C.POINTER(C.c_double)
_F.fs_new.restype=C.c_void_p; _F.fs_new.argtypes=[C.c_int]*3+[C.c_char_p,_P]+[C.c_double]*5+[_P]*3; _F.fs_search.restype=C.c_double; _F.fs_search.argtypes=[C.c_void_p,_P,_P,C.c_int,C.c_int,C.c_double,C.POINTER(C.c_int)]; _F.fs_free.argtypes=[C.c_void_p]
def _p(x): return x.ctypes.data_as(_P)
def plan(I,classes=64,rounds=2):
    """Slot plan with a lower bound: search from three starts, polish, then a lower bound on the plan's own reset graph (whose plan is tried as a new start)."""
    S=Graph(I,classes=classes); D=no_closures(I); t0=time.time(); starts=[D,1.3*D,lower_bound(I,merge_graph(I,4),imitate=False)['x']]; r=[S.search(x,steps=(.3,.1,.03,.01),reach=0) for x in starts]; spread=max(a[0] for a in r)/min(a[0] for a in r)-1
    z,x=S.search(min(r,key=lambda a:a[0])[1],steps=(.03,.01,.003),reach=2); lb=-1e99; bounds=[]
    for k in range(rounds):
        H=Graph(I,classes=32); H.solve(x); o=lower_bound(I,H.graph()); lb=max(lb,o['safe']); bounds.append((o['safe'],o['price'])); a,b=S.search(o['x'],steps=(.1,.03,.01),reach=0)
        if a<z*(1-2e-4): z,x=S.search(b,steps=(.03,.01,.003),reach=2)
        else: break
    return dict(x=x,lb=lb,bounds=bounds,spread=spread,sec=time.time()-t0)
def judge(I,x,classes=256,n=20000):
    E=Graph(I,classes=classes); E.solve(x); E.certify(n); return E
def need_first_all(I,rounds=8):
    """Linear program that hands slots and premium pickups to whoever needs them most (what a multistage stochastic program would solve).
    Each round solves it on the graph of the previous round's plan. The rounds can swing, so every plan is priced by the program's own objective on its own graph.
    Returns the plans and those prices."""
    g=merge_graph(I,5); X=[]; V=[]
    for k in range(rounds):
        x=lower_bound(I,g,cuts=False)['x']; H=Graph(I,classes=32); H.solve(x); g=H.graph(); X.append(x); V.append(lower_bound(I,g,cuts=False,plan=x)['value'])
        if k>1 and max(np.abs(X[-1]-X[-2]))<1e-3*I.D: break
    return X,np.array(V)
def need_first(I,rounds=8):
    X,V=need_first_all(I,rounds); return X[int(np.argmin(V))]
def two_stage(I,n=400,seed=0):
    """First-come booking, but the closure calendar becomes known once slots are set. The calendar without closures is one stratum, the rest are sampled."""
    r=np.random.default_rng(seed); T=I.T; p0=(1-I.q)**T; g=np.ones((n,T),np.uint8); k=1
    while k<n:
        prev=1; row=np.ones(T,np.uint8)
        for t in range(T): row[t]=r.random()>=(I.q if prev else I.s); prev=row[t]
        if row.all(): continue
        g[k]=row; k+=1
    w=np.full(n,(1-p0)/(n-1)); w[0]=p0; h=_F.fs_new(T,I.m,n,g.tobytes(),_p(w),I.nu,I.lam,I.g,I.e,I.tau,_p(I.w),_p(I.c),_p(I.d)); x=no_closures(I); st=np.array([.3,.1,.03,.01])*I.D; ev=C.c_int(0); _F.fs_search(h,_p(x),_p(st),len(st),6,1e-5,C.byref(ev)); _F.fs_free(h); return x
def no_closures(I):
    """One slot for every box that asks if the gate never closes: ready boxes plus the previous day's no-shows."""
    x=np.zeros(I.T); b=0.
    for t,d in enumerate(I.d.sum(1)): x[t]=b+d; b=I.nu*x[t]
    return x
ignore=no_closures
def skip_noshows(I): return plan(I.but(nu=0.))['x']        # plans as if every booking were kept
def scaled(I,x0): return x0/(1-I.nu)                      # rule of thumb: that plan, scaled up for no-shows
def buffer(I,classes=64):
    S=Graph(I,classes=classes); D=no_closures(I); f=lambda k:S.solve(k*D,1e-6); ks=np.arange(1,2.61,.1); k=ks[np.argmin([f(a) for a in ks])]; fine=np.arange(max(1,k-.1),k+.101,.02); k=fine[np.argmin([f(a) for a in fine])]; return k*D
