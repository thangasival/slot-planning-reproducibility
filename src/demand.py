"""Planning when daily demand is random as well as the gate (Sections 3 to 5). Demand of day t is d[t]*xi with xi one of J values, independent between days.
Everything here also covers known demand (J=1)."""
import ctypes as C, numpy as np, os, time, scipy.sparse as sp, highspy
from scipy.stats import norm
from slots import Instance
_R=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'randomdemand.so')); _P=C.POINTER(C.c_double); _I=C.POINTER(C.c_int); _V=C.c_void_p; _D=C.c_double
_R.rd_new.restype=_V; _R.rd_new.argtypes=[C.c_int]*4+[_D]*7+[_P]*5; _R.rd_solve.restype=_D; _R.rd_solve.argtypes=[_V,_P,_D,C.c_int,_P]; _R.rd_free.argtypes=[_V]; _R.rd_cold.argtypes=[_V]
_R.rd_bounds.argtypes=[_V,_P,_P]; _R.rd_certify.argtypes=[_V,_P,C.c_long,_D,C.c_long,_P]; _R.rd_search.restype=_D; _R.rd_search.argtypes=[_V,_P,_P,C.c_int,C.c_int,C.c_int,_D,C.c_int,_I]
_R.rd_graph.restype=C.c_int; _R.rd_graph.argtypes=[_V,_I,_I,_P,_I,_I,_P,_P]
def _p(x): return x.ctypes.data_as(_P)
def _a(x): return np.ascontiguousarray(x,dtype=float)
INF=highspy.kHighsInf
def lognormal(cv,J=5):
    """J equally likely values: the means of a lognormal with mean 1 and coefficient of variation cv over J equal slices"""
    if cv==0 or J==1: return np.ones(1),np.ones(1)
    s=np.sqrt(np.log(1+cv*cv)); e=norm.ppf(np.arange(J+1)/J); z=J*np.diff(norm.cdf(e-s)); return z,np.full(J,1/J)
class DGraph:
    def __init__(self,I,z=(1.,),f=(1.,),classes=32):
        self.I=I; self.z=_a(z); self.f=_a(f); self.J=len(self.z); self.K=classes; assert abs(self.f@self.z-1)<1e-9
        self.h=_R.rd_new(I.T,I.m,classes,self.J,I.q,I.s,I.nu,I.lam,I.g,I.e,I.tau,_p(I.w),_p(I.c),_p(I.d),_p(self.z),_p(self.f))
    def __del__(self):
        if getattr(self,'h',None): _R.rd_free(self.h)
    def solve(self,x,tol=1e-7,maxit=5000,cold=True):
        if cold: _R.rd_cold(self.h)
        self.x=_a(x).copy(); i=np.zeros(8); self.cost=_R.rd_solve(self.h,_p(self.x),tol,maxit,_p(i)); self.residual,self.iterations,self.premium,self.boxdays,self.left,self.nodes=i[:6]; return self.cost
    def bounds(self): o=np.zeros(4); _R.rd_bounds(self.h,_p(self.x),_p(o)); self.costerr,self.eta,self.meandisp,self.boxerr=o; return o
    def certify(self,n=20000,seed=1,qs=.15): o=np.zeros(4); _R.rd_certify(self.h,_p(self.x),n,qs,seed,_p(o)); self.real=self.cost+o[0]; self.real_se,self.gain,self.gain_se=o[1:]; return self.real
    def search(self,x,steps=(.3,.1,.03,.01),reach=0,passes=6,tol=1e-5,maxev=10**9):
        x=_a(x).copy(); ev=C.c_int(0); st=_a(np.array(steps)*self.I.D); _R.rd_cold(self.h); z=_R.rd_search(self.h,_p(x),_p(st),len(st),reach,passes,tol,maxev,C.byref(ev)); self.evals=ev.value; return z,x
    def graph(self):
        n=_R.rd_graph(self.h,None,None,None,None,None,None,None); i=lambda *a:np.zeros(a,np.int32); q=lambda z:z.ctypes.data_as(_I); g=dict(day=i(n),open=i(n),p=np.zeros(n),n1=i(n,self.J),n0=i(n,self.J),b0=np.zeros((n,self.I.m)),beta=np.zeros((n,self.J,self.I.m)),z=self.z,f=self.f)
        _R.rd_graph(self.h,q(g['day']),q(g['open']),_p(g['p']),q(g['n1']),q(g['n0']),_p(g['b0']),_p(g['beta'])); return g
from lowerbound import certified_gap
def gate_graph(I,z,f,M=4):
    """Graph that does not depend on a plan: start node = (day, last M gate states)"""
    from lowerbound import merge_graph
    g=merge_graph(I,M); J=len(z); r=lambda a:np.repeat(np.asarray(a)[:,None],J,1); return dict(day=g['day'],open=g['open'],p=g['p'],n1=r(g['c1']),n0=r(g['c0']),z=np.asarray(z,float),f=np.asarray(f,float))
def bound(I,G,cuts=True,imitate=True,plan=None,solver='ipm',slack=0.):
    """Theorem 3 with random demand: value and safe value of the program (LB) on any merged graph. Needs the same class mix on every day."""
    end=getattr(I,'end',I.g); assert end==I.g or not cuts,'the cuts assume that a box left at the end costs the premium price'
    T,m=I.T,I.m; z,f=G['z'],G['f']; J=len(z); sd=np.asarray(G['day']); so=np.asarray(G['open']).astype(bool); sp_=np.asarray(G['p']); n=len(sd); N=n*J
    par=np.repeat(np.arange(n),J); jj=np.tile(np.arange(J),n); day,op,p=sd[par],so[par],sp_[par]*f[jj]; on=np.flatnonzero(op); K=len(on); sid=np.full(N,-1); sid[on]=np.arange(K); ks=range(m); nu=I.nu; a=1-nu
    D=I.d.sum(1); h=I.d.sum(0)/I.d.sum(); assert np.abs(I.d-D[:,None]*h).max()<1e-9*max(1,D.max()),'days must have the same class mix'
    # columns: plan T | start backlog n*m | backlog N*m | slots K*m | premium K*m | running totals
    b0=lambda i,k:T+i*m+k; B=lambda i,k:T+n*m+i*m+k; S=lambda i,k:T+(n+N)*m+sid[i]*m+k; Y=lambda i,k:T+(n+N+K)*m+sid[i]*m+k; nc=T+(n+N+2*K)*m; al=np.arange(N); an=np.arange(n)
    cost=np.zeros(nc); cost[:T]=I.c
    for k in ks: cost[B(al,k)]=p*(I.w[k]+I.lam+np.where(day==T,end,0)); cost[Y(on,k)]=p[on]*I.g*a
    R,Q,V,L,H=[],[],[],[],[]; r=0
    def add(rw,c,v): R.append(np.asarray(rw)); Q.append(np.asarray(c)); V.append(np.broadcast_to(v,np.shape(rw)).astype(float))
    def rows(k,lo,hi):
        nonlocal r
        L.append(np.broadcast_to(lo,k).astype(float)); H.append(np.broadcast_to(hi,k).astype(float)); r+=k
    n1,n0=np.asarray(G['n1']).ravel(),np.asarray(G['n0']).ravel()
    for k in ks:
        add(r+an,b0(an,k),1.)
        for o,ch in ((1,n1),(0,n0)): v=np.flatnonzero(ch>=0); po=np.where(op[v],1-I.q,1-I.s); pr=po if o else 1-po; v,pr=v[pr>0],pr[pr>0]; add(r+ch[v],B(v,k),-p[v]*pr/sp_[ch[v]])
        rows(n,0,0)
        add(r+al,B(al,k),1.); add(r+al,b0(par,k),-1.); add(r+on,S(on,k),a); add(r+on,Y(on,k),a); q_=I.d[day-1,k]*z[jj]; rows(N,q_,q_)
        if nu>0: add(r+np.arange(K),B(on,k),1.); add(r+np.arange(K),S(on,k),-nu); add(r+np.arange(K),Y(on,k),-nu); rows(K,0,INF)
    for k in ks: add(r+np.arange(K),S(on,k),1.)
    add(r+np.arange(K),day[on]-1,-1.); rows(K,-INF,0)
    for k in ks: add(r+np.arange(K),Y(on,k),1.)
    rows(K,-INF,I.e); extra=0
    if cuts:
        for k in range(1,m): add(r+np.arange(K),S(on,k),1.); add(r+np.arange(K),S(on,k-1),-h[k]/h[k-1]); rows(K,0,INF)
    im=[]
    if cuts and imitate:
        sl=.2785*I.tau; w=np.zeros((T+2,2)); e=np.zeros((T+2,2)); e[T]=1
        for t in range(T-1,0,-1):
            for o,c in ((1,I.q),(0,I.s)): w[t,o]=c*(1+w[t+1,0])+(1-c)*nu*(1+w[t+1,1]); e[t,o]=c*e[t+1,0]+(1-c)*nu*e[t+1,1]
        prs=[(k,j) for k in ks for j in range(k)]; extra=len(prs)*T; last=al[day==T]; pre=np.flatnonzero(day<T); oi=op.astype(int)
        for c,(k,j) in enumerate(prs):
            kap=h[k]/h[j]; V0=nc+c*T; tt=np.arange(T); add(r+tt,V0+tt,1.); add(r+tt[1:],V0+tt[1:]-1,-1.); rw=r+day-1
            add(rw,B(al,k),p*I.w[k]); add(rw[on],Y(on,k),p[on]*I.g*a); add(rw[last],B(last,k),p[last]*I.g); add(rw,B(al,j),-kap*p*(I.w[k]+sl*op)); add(rw[on],Y(on,j),-kap*p[on]*(I.g+sl)*a); add(rw[last],B(last,j),-kap*p[last]*I.g); rows(T,0,0)
            v=I.w[k]*w[day,oi]+I.g*e[day,oi]*(day<T); add(r+tt,V0+tt,1.); add(r+day[pre]-1,B(pre,k),-p[pre]*v[pre]); add(r+day[pre]-1,B(pre,j),kap*p[pre]*v[pre]); im.append(r+tt); rows(T,-slack,INF)
            W=I.w[k]*(1+w[day[on],1])+I.g*e[day[on],1]; be=1/(1+np.exp(-np.clip((W-I.g)/I.tau,-40,40))); o2=on[be>1e-3]; be=be[be>1e-3]; add(r+np.arange(len(o2)),Y(o2,k),1.); add(r+np.arange(len(o2)),Y(o2,j),-kap*be); rows(len(o2),0,INF)
    ncol=nc+extra; cost=np.concatenate([cost,np.zeros(extra)]); A=sp.csc_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(Q))),shape=(r,ncol)); rl,ru=np.concatenate(L),np.concatenate(H)
    lp=highspy.HighsLp(); lp.num_col_,lp.num_row_=ncol,r; lp.col_cost_=cost; lb=np.zeros(ncol); lb[nc:]=-slack; ub=np.full(ncol,INF)
    if plan is not None: lb[:T]=ub[:T]=plan
    lp.col_lower_,lp.col_upper_=lb,ub; lp.row_lower_,lp.row_upper_=rl,ru; lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_,lp.a_matrix_.index_,lp.a_matrix_.value_=A.indptr,A.indices,A.data
    s=highspy.Highs(); s.setOptionValue('output_flag',False); s.setOptionValue('threads',1); s.setOptionValue('solver',solver); s.setOptionValue('run_crossover','off'); s.passModel(lp); t0=time.time(); s.run(); sol=s.getSolution()
    # safe value: Lagrangian bound at the solver's dual prices, with variables held between bounds no sensible plan violates
    y=np.array(sol.row_dual); y=np.where((y>0)&(rl<=-1e29),0,np.where((y<0)&(ru>=1e29),0,y)); red=cost-A.T@y; cum=np.cumsum(I.d,0)*z.max(); tot=I.d.sum()*z.max(); hi=np.full(ncol,1.); hi[:T]=tot
    for k in ks: hi[b0(an,k)]=cum[sd-1,k]; hi[B(al,k)]=cum[day-1,k]; hi[S(on,k)]=cum[day[on]-1,k]; hi[Y(on,k)]=np.minimum(cum[day[on]-1,k],I.e)
    if extra: hi[nc:]=tot*(I.w[0]*T+I.g+I.tau*T)*h.max()/h.min()
    lo=np.maximum(lb,-hi); up=np.minimum(ub,np.maximum(hi,lo)); fr=lambda q:np.where(np.abs(q)>=1e29,0,q); safe=np.sum(np.where(y>0,fr(rl),fr(ru))*y)+np.sum(np.where(red>0,red*lo,red*up))
    # what the safe value loses per unit of slack in the imitation cuts (Theorem 3(b))
    price=(np.maximum(y[np.concatenate(im)],0).sum()+np.maximum(red[nc:],0).sum()) if im else 0.
    return dict(price=price,value=s.getInfo().objective_function_value,safe=safe,x=np.array(sol.col_value)[:T],sec=time.time()-t0,rows=r,cols=ncol,nnz=A.nnz)
def base_plan(I):
    x=np.zeros(I.T); b=0.
    for t,d in enumerate(I.d.sum(1)): x[t]=b+d; b=I.nu*x[t]
    return x
def factor(G,x,lo=.9,hi=2.6):
    """best single factor for a plan, under first-come booking"""
    f=lambda k:G.solve(k*x,1e-6); ks=np.arange(lo,hi,.1); k=ks[np.argmin([f(a) for a in ks])]; fi=np.arange(max(.05,k-.1),k+.101,.02); return fi[np.argmin([f(a) for a in fi])]
def plan(I,z=(1.,),f=(1.,),classes=32,bclasses=16,rounds=2):
    """Algorithm 2: search from three starts, polish, bound on the plan's own graph, repeat if the bound's plan helps."""
    G=DGraph(I,z,f,classes); t0=time.time(); x0=base_plan(I); k=factor(G,x0); starts=[x0*k,bound(I,gate_graph(I,z,f,4),imitate=False)['x']]; ev=0; rs=[]
    for s in starts: rs.append(G.search(s,steps=(.2,.07,.02),reach=0)); ev+=G.evals
    c,x=G.search(min(rs,key=lambda a:a[0])[1],steps=(.03,.01,.004),reach=2); ev+=G.evals; ts=time.time()-t0; lb=-1e99; bounds=[]
    for _ in range(rounds):
        H=DGraph(I,z,f,bclasses); H.solve(x); o=bound(I,H.graph()); lb=max(lb,o['safe']); bounds.append((o['safe'],o['price'])); a,y=G.search(o['x'],steps=(.1,.03,.01),reach=0); ev+=G.evals
        if a<c*(1-2e-4): c,x=G.search(y,steps=(.03,.01,.004),reach=2); ev+=G.evals
        else: break
    return dict(x=x,lb=lb,bounds=bounds,cost=c,evals=ev,spread=max(r[0] for r in rs)/min(r[0] for r in rs)-1,sec=time.time()-t0,search_sec=ts,lp=(o['rows'],o['cols'],o['sec']))
def neediest(I,z,f,classes=16,rounds=6):
    """stochastic program that serves the most urgent first, solved on the graph of its own plan; best round by its own objective"""
    g=gate_graph(I,z,f,4); X,V=[],[]
    for k in range(rounds):
        x=bound(I,g,cuts=False)['x']; H=DGraph(I,z,f,classes); H.solve(x); g=H.graph(); X.append(x); V.append(bound(I,g,cuts=False,plan=x)['value'])
        if k>1 and np.abs(X[-1]-X[-2]).max()<2e-3*I.D: break
    return X[int(np.argmin(V))]
def judge(I,x,z,f,classes=128,n=20000): E=DGraph(I,z,f,classes); E.solve(x); E.certify(n); return E
def certificate(I,P,z=(1.,),f=(1.,)):
    """gap to the lower bound of a plan returned by either planner, judged on a graph fine enough that owners could gain almost nothing"""
    return certified_gap(P,judge(I,P['x'],z,f,1024))
