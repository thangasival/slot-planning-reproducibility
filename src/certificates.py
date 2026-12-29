"""Certified gaps of all plans (Theorem 3(b)). Each plan is computed again and judged on a graph with 1,024 classes, so that owners could gain almost nothing.
usage: certificates.py part parts out.jsonl"""
import sys,json,time,numpy as np
from benchmark import GROUPS,instance
import demand as D, planners as L
from ports import generate
from lowerbound import certified_gap
K=1024
def conditions(E):
    """Conditions of Theorem 3(b), checked at every open node: tries for premium do not increase with k, and are at least those of an owner who faces unlimited slots.
    Returns the largest violation of each (zero or negative: satisfied)."""
    I=E.I; T=I.T; w=np.zeros((T+2,2)); e=np.zeros((T+2,2)); e[T]=1
    for t in range(T-1,0,-1):
        for o,c in ((1,I.q),(0,I.s)): w[t,o]=c*(1+w[t+1,0])+(1-c)*I.nu*(1+w[t+1,1]); e[t,o]=c*e[t+1,0]+(1-c)*I.nu*e[t+1,1]
    G=E.graph(); on=G['open']==1; b=G['beta'][on]; d=G['day'][on]; W=I.w[None]*(1+w[d,1])[:,None]+I.g*e[d,1][:,None]; lo=1/(1+np.exp(-np.clip((W-I.g)/I.tau,-40,40)))
    return float(np.diff(b,axis=2).max()),float((lo[:,None,:]-b).max())
def record(P,E,sec,**key): c=conditions(E); return dict(key,order=c[0],eager=c[1],cost=E.real,se=E.real_se,gain=E.gain/E.real,gain_se=E.gain_se/E.real,price=P['bounds'][-1][1],plain_gap=E.real/P['lb']-1,gap=certified_gap(P,E),sec=sec,x=[round(float(v),4) for v in P['x']])
def general(g,s): t=time.time(); I,z,f=instance(g,s); P=D.plan(I,z,f); return record(P,D.judge(I,P['x'],z,f,K),time.time()-t,set='general',group=g,seed=s)
def uncertain(port,s,q,cv): t=time.time(); I=generate(port,(q,1-7/16),s,nu=.05); z,f=D.lognormal(cv,5); P=D.plan(I,z,f); return record(P,D.judge(I,P['x'],z,f,K),time.time()-t,set='uncertain',port=port,seed=s,q=q,cv=cv)
def known(port,s,q,nu): t=time.time(); I=generate(port,(q,1-7/16),s,nu=nu) if nu else generate(port,(q,1-7/16),s); P=L.plan(I); return record(P,D.judge(I,P['x'],(1.,),(1.,),K),time.time()-t,set='known',port=port,seed=s,q=q,nu=nu)
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; S=(1,2,3,4,5,6,7,8,9,10); Q=(.7/149,.01,.02,.05,.10)
    jobs=[(general,(g,s)) for s in range(10) for g in GROUPS]+[(uncertain,(p,s,q,c)) for s in S[:5] for q in (.01,.02,.05,.10) for c in (.2,.4) for p in ('Sydney','Melbourne')]+[(known,(p,s,q,n)) for s in S for q in Q for n in (0,.05,.14) for p in ('Sydney','Melbourne')]
    with open(out,'a') as o:
        for i,(h,a) in enumerate(jobs):
            if i%parts==part: o.write(json.dumps(h(*a))+'\n'); o.flush()
