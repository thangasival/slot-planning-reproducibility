"""Lower bound on the cost of EVERY slot plan under first-come booking (Theorem 3): one linear program on a merge graph.
The program chooses the plan and also who gets each slot and each premium pickup, subject to share cuts that every first-come outcome satisfies.
Averaging a full-tree outcome over the histories in a node keeps every constraint, so any merge graph gives a valid bound; the reset graph of the
best plan found so far makes that averaging harmless at that plan."""
import numpy as np, scipy.sparse as sp, highspy, time
INF=highspy.kHighsInf
def merge_graph(I,M):
    """Plan-independent graph: node = (day, last M gate states)."""
    T=I.T; M=min(M,T); n=[0]+[1<<min(t,M) for t in range(1,T+1)]; off=np.concatenate([[0],np.cumsum(n[1:])]).astype(int); N=off[-1]
    g=dict(day=np.zeros(N,int),open=np.zeros(N,int),p=np.zeros(N),c1=-np.ones(N,int),c0=-np.ones(N,int)); g['p'][0],g['p'][1]=I.q,1-I.q
    for t in range(1,T+1):
        i=off[t-1]+np.arange(n[t]); a=np.arange(n[t]); g['day'][i]=t; g['open'][i]=a&1
        if t<T:
            po=np.where(a&1,1-I.q,1-I.s); mk=n[t+1]-1
            for o,pr in ((1,po),(0,1-po)): j=off[t]+(((a<<1)|o)&mk); g['c%d'%o][i]=j; np.add.at(g['p'],j,g['p'][i]*pr)
    keep=g['p']>0; new=np.cumsum(keep)-1                      # histories that cannot happen are dropped
    for c in ('c1','c0'): g[c]=np.where(g[c]>=0,np.where(keep[np.maximum(g[c],0)],new[np.maximum(g[c],0)],-1),-1)
    return {a:b[keep] for a,b in g.items()}
def shares(I):
    """H[t,j]: largest share the j+1 most urgent classes have in any day's newly ready boxes up to day t."""
    c=np.cumsum(I.d,1); D=I.d.sum(1,keepdims=True); f=np.where(D>0,c/np.where(D>0,D,1),0); return np.maximum.accumulate(f,0)
def lower_bound(I,G,cuts=True,imitate=True,plan=None,solver='ipm',crossover=False,slack=0.):
    T,m=I.T,I.m; day,op,p=np.asarray(G['day']),np.asarray(G['open']).astype(bool),np.asarray(G['p']); N=len(day); on=np.flatnonzero(op); K=len(on); sid=np.full(N,-1); sid[on]=np.arange(K); ks=np.arange(m); nu=I.nu; a=1-nu   # a granted pickup is completed with chance a
    B=lambda n,k: T+n*m+k; S=lambda n,k: T+N*m+sid[n]*m+k; Y=lambda n,k: T+N*m+K*m+sid[n]*m+k; ncol=T+N*m+2*K*m
    cost=np.zeros(ncol); cost[:T]=I.c
    for k in ks: cost[B(np.arange(N),k)]=p*(I.w[k]+I.lam+np.where(day==T,I.g,0)); cost[Y(on,k)]=p[on]*I.g*a
    R,Cc,V=[],[],[]; add=lambda r,c,v:(R.append(np.asarray(r)),Cc.append(np.asarray(c)),V.append(np.broadcast_to(v,np.shape(r)).astype(float)))
    allN=np.arange(N); lo=np.zeros(N*m); hi=np.zeros(N*m)
    for k in ks:
        add(allN*m+k,B(allN,k),1.); add(on*m+k,S(on,k),a); add(on*m+k,Y(on,k),a); lo[allN*m+k]=hi[allN*m+k]=I.d[day-1,k]
        for o,ch in ((1,np.asarray(G['c1'])),(0,np.asarray(G['c0']))):
            v=np.flatnonzero(ch>=0); po=np.where(op[v],1-I.q,1-I.s); pr=po if o else 1-po; add(ch[v]*m+k,B(v,k),-p[v]*pr/p[ch[v]])
    r=N*m; L=[lo]; H=[hi]
    for k in ks: add(r+np.arange(K),S(on,k),1.)
    add(r+np.arange(K),day[on]-1,-1.); L.append(np.full(K,-INF)); H.append(np.zeros(K)); r+=K
    for k in ks: add(r+np.arange(K),Y(on,k),1.)
    L.append(np.full(K,-INF)); H.append(np.full(K,I.e)); r+=K
    if nu>0:                                                   # grants cannot exceed boxes asking, so at least a share nu of the grants still waits
        for k in ks: add(r+np.arange(K),B(on,k),1.); add(r+np.arange(K),S(on,k),-nu); add(r+np.arange(K),Y(on,k),-nu); L.append(np.zeros(K)); H.append(np.full(K,INF)); r+=K
    prop=all(np.ptp(I.d[I.d.sum(1)>0,k]/I.d.sum(1)[I.d.sum(1)>0])<1e-9 for k in ks)   # every day's ready boxes have the same class mix
    if cuts and prop:
        # Share cuts, equal mix: premium pickups thin out urgent classes faster, so relative to its size no class gets fewer slots than a more urgent one
        for k in range(1,m):
            f=I.d[:,k].sum()/I.d[:,k-1].sum(); add(r+np.arange(K),S(on,k),1.); add(r+np.arange(K),S(on,k-1),-f); L.append(np.zeros(K)); H.append(np.full(K,INF)); r+=K
    elif cuts:
        # Share cuts, changing mix: the j most urgent classes never get a larger share of slots than their largest share in any day's ready boxes so far
        h=shares(I)
        for j in range(m-1):
            f=h[day[on]-1,j]
            for k in ks: add(r+np.arange(K),S(on,k),(1-f) if k<=j else -f)
            L.append(np.full(K,-INF)); H.append(np.zeros(K)); r+=K
    extra=0; im=[]
    if cuts and imitate:
        # Imitation cuts, one per day t and pair (k, j) with j more urgent than k: up to day t, class k has not paid more than if it had copied class j.
        # Odds do not depend on class, so copying is always possible; class k has at least as many boxes left as its copy would have, and each still costs something.
        loss=.2785*I.tau
        # Eagerness cuts: even with unlimited slots an unserved box waits until the next open day. That best case bounds the chance that class k tries for premium from below.
        wait=np.zeros((T+2,2))                                    # least expected days still to wait (closed days and no-shows, with unlimited slots), after an open [1] or closed [0] day t
        for t in range(T-1,0,-1): wait[t,1]=I.q*(1+wait[t+1,0])+(1-I.q)*nu*(1+wait[t+1,1]); wait[t,0]=I.s*(1+wait[t+1,0])+(1-I.s)*nu*(1+wait[t+1,1])
        reach_end=np.zeros((T+2,2)); reach_end[T]=1               # least chance of still waiting at the end
        for t in range(T-1,0,-1): reach_end[t,1]=I.q*reach_end[t+1,0]+(1-I.q)*nu*reach_end[t+1,1]; reach_end[t,0]=I.s*reach_end[t+1,0]+(1-I.s)*nu*reach_end[t+1,1]
        pairs=[(k,j) for k in ks for j in range(k) if np.all(I.d[I.d[:,k]>0,j]>0)]; extra=len(pairs)*T
        for c,(k,j) in enumerate(pairs):
            pos=I.d[:,k]>0; kap=np.max(I.d[pos,k]/I.d[pos,j]); V0=ncol+c*T
            # running total: V[t] = V[t-1] + copy's cost on day t - own cost on day t >= 0
            row=r+day-1; end=allN[day==T]; add(r+np.arange(T),V0+np.arange(T),1.); add(r+1+np.arange(T-1),V0+np.arange(T-1),-1.)
            add(row,B(allN,k),p*I.w[k]); add(row[on],Y(on,k),p[on]*I.g*a); add(row[end],B(end,k),p[end]*I.g)
            add(row,B(allN,j),-kap*p*(I.w[k]+loss*op)); add(row[on],Y(on,j),-kap*p[on]*(I.g+loss)*a); add(row[end],B(end,j),-kap*p[end]*I.g); L.append(np.zeros(T)); H.append(np.zeros(T)); r+=T
            if prop:
                v=I.w[k]*wait[day,op.astype(int)]+I.g*reach_end[day,op.astype(int)]*(day<T); pre=np.flatnonzero(day<T)   # least future cost of a box still waiting
                add(r+np.arange(T),V0+np.arange(T),1.); add(r+day[pre]-1,B(pre,k),-p[pre]*v[pre]); add(r+day[pre]-1,B(pre,j),kap*p[pre]*v[pre]); im.append(r+np.arange(T)); L.append(np.full(T,-slack)); H.append(np.full(T,INF)); r+=T
                W=I.w[k]*(1+wait[day[on],1])+I.g*reach_end[day[on],1]; z=np.clip((W-I.g)/I.tau,-40,40); be=1/(1+np.exp(-z)); keep=be>1e-3; o2=on[keep]
                add(r+np.arange(len(o2)),Y(o2,k),1.); add(r+np.arange(len(o2)),Y(o2,j),-kap*be[keep]); L.append(np.zeros(len(o2))); H.append(np.full(len(o2),INF)); r+=len(o2)
    ncol+=extra; cost=np.concatenate([cost,np.zeros(extra)])
    A=sp.csc_matrix((np.concatenate([v.ravel() for v in V]),(np.concatenate([x.ravel() for x in R]),np.concatenate([x.ravel() for x in Cc]))),shape=(r,ncol)); lp=highspy.HighsLp(); lp.num_col_,lp.num_row_=ncol,r; lp.col_cost_=cost; lb=np.zeros(ncol); lb[ncol-extra:]=-slack; ub=np.full(ncol,INF)
    if extra and not prop:                                    # with a changing mix only the whole-horizon version of the imitation cut is proven
        lb[ncol-extra:]=-INF; lb[ncol-extra+T-1::T]=-slack
    if plan is not None: lb[:T]=ub[:T]=plan
    lp.col_lower_,lp.col_upper_=lb,ub; lp.row_lower_,lp.row_upper_=np.concatenate(L),np.concatenate(H); lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_,lp.a_matrix_.index_,lp.a_matrix_.value_=A.indptr,A.indices,A.data
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('solver',solver); h.setOptionValue('run_crossover','on' if crossover else 'off'); h.passModel(lp); t0=time.time(); h.run()
    info=h.getInfo(); sol=h.getSolution(); st=h.getModelStatus()
    # safe value: Lagrangian bound at the solver's dual prices, with every variable held between bounds no sensible plan violates; valid whatever the solver's tolerance
    rl,ru=np.concatenate(L),np.concatenate(H); y=np.array(sol.row_dual); y=np.where((y>0)&(rl<=-1e29),0,np.where((y<0)&(ru>=1e29),0,y)); red=cost-A.T@y; cum=np.cumsum(I.d,0); tot=I.d.sum()
    hi_=np.full(ncol,1.); hi_[:T]=tot
    for k in ks: hi_[B(allN,k)]=cum[day-1,k]; hi_[S(on,k)]=cum[day[on]-1,k]; hi_[Y(on,k)]=np.minimum(cum[day[on]-1,k],I.e)
    if extra: hi_[ncol-extra:]=tot*(I.w[0]*T+I.g+I.tau*T)*np.max(I.d.sum(0))/np.min(I.d.sum(0)[I.d.sum(0)>0])
    lo_=np.maximum(lb,-hi_); up_=np.minimum(ub,np.maximum(hi_,lo_)); safe=np.sum(np.where(y>0,np.where(rl<=-1e29,0,rl),np.where(ru>=1e29,0,ru))*y)+np.sum(np.where(red>0,red*lo_,red*up_))
    # what the safe value loses per unit of slack in the imitation cuts (Theorem 3(b))
    held=np.zeros(ncol,bool)
    if extra: held[ncol-extra:]=lb[ncol-extra:]>-1e29
    price=np.maximum(red[held],0).sum()+(np.maximum(y[np.concatenate(im)],0).sum() if im else 0.)
    return dict(price=price,value=info.objective_function_value,safe=safe,x=np.array(sol.col_value)[:T],sec=time.time()-t0,rows=r,cols=ncol,status=str(st))
def certified_gap(P,E):
    """Estimated gap between a plan's cost under the graph's choices and the lower bound of Theorem 3(b), which covers those choices and every exact equilibrium.
    The bound is lowered by its price per unit of slack times what owners could gain. Two standard errors are added to the simulated cost and gain."""
    d=max(E.gain,0)+2*E.gain_se if E.I.e>0 else 0.   # without premium pickups owners have no choice to make
    return (E.real+2*E.real_se)/max(lb-pr*d for lb,pr in P['bounds'])-1
