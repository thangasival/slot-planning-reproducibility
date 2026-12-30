"""Accuracy of the reset graph: against the exact history tree (13 days), against replay on true histories (28 days), over the horizon, and the decay rate of Theorem 2."""
import json, csv, os, sys, time, numpy as np; from planners import *; from ports import *
rows=[]
def add(table,label,A,ref=None,exact=None,sec=None):
    r=dict(table=table,label=label,states=int(A.nodes),predicted_error=100*(A.cost/(ref or A.real)-1),realised_error=100*(A.real/ref-1) if ref else '',gain_bound=100*A.gain/A.real,gain_se=100*A.gain_se/A.real,exact_gain=100*exact/A.real if exact is not None else '',guaranteed_cost_error=100*A.costerr/A.real,merged_probability_per_day=A.mergedprob/A.I.T,ms=1000*sec if sec else ''); rows.append(r); print('  '.join('%s %s'%(k,('%.4f'%v if isinstance(v,float) else v)) for k,v in r.items() if v!=''),flush=True)
for q in (.02,.10):
    I=generate('Sydney',(q,1-7/16),1,T=13); P=plan(I,rounds=1); x=P['x']; F=Graph(I,floor=0,L=13); zf=F.solve(x,1e-10,20000); print('13 days q=%.2f, exact tree %d states merged at resets, 16382 without'%(q,F.nodes))
    for M in (4,6,8,10): A=Graph(I,floor=0,L=M,M=M,bylast=True); A.solve(x); A.certify(); add('13d q=%.2f'%q,'memory %d days'%M,A,zf,A.exact_gain())
    for K in (8,16,32,64,128,256): A=Graph(I,classes=K); A.solve(x); A.certify(); add('13d q=%.2f'%q,'%d classes'%K,A,zf,A.exact_gain())
R=[r for r in map(json.loads,open(os.environ.get('RESULTS','results')+'/certificates.jsonl')) if r['set']=='known' and r['nu']==0]
for q in (7/1490,.02,.10):
    r=[r for r in R if r['port']=='Sydney' and r['seed']==1 and abs(r['q']-q)<1e-9][0]; I=generate('Sydney',(q,1-7/16),1); x=np.array(r['x']); print('28 days q=%.4f slots per box %.3f'%(q,x.sum()/I.d.sum()))
    for M in (6,8,10,12): A=Graph(I,floor=0,L=M,M=M,bylast=True); t=time.time(); A.solve(x); s=time.time()-t; A.certify(100000); add('28d q=%.4f'%q,'memory %d days'%M,A,sec=s)
    for K in (16,64,256): A=Graph(I,classes=K); t=time.time(); A.solve(x); s=time.time()-t; A.certify(100000); add('28d q=%.4f'%q,'%d classes'%K,A,exact=A.exact_gain() if K==64 else None,sec=s)
for q in (.02,.10):
    for T in (28,56,112):
        I=generate('Sydney',(q,1-7/16),1,T=T); x=I.d.sum(1)*(1.16 if q==.02 else 1.67)
        for K in (64,256): A=Graph(I,classes=K); t=time.time(); A.solve(x); s=time.time()-t; A.certify(40000); add('horizon q=%.2f'%q,'%d days, %d classes'%(T,K),A,sec=s)
with open(sys.argv[1] if len(sys.argv)>1 else 'accuracy.csv','w') as f: w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(rows)
print('Theorem 2: chance that no day in the last j has cleared, steady demand, spare share a = 1 - demand/slots')
def rate(q,s,a):
    th=np.linspace(0,12,24001); tr=(1-q)+s*np.exp(th); det=(1-q)*s*np.exp(th)-q*np.exp(th)*(1-s); lam=(tr+np.sqrt(tr*tr-4*det))/2; v=np.exp(-th*a)*lam; i=np.argmin(v); t=th[i]; M=np.array([[1-q,q*np.exp(t)],[1-s,s*np.exp(t)]]); ev,V=np.linalg.eig(M); u=np.abs(V[:,np.argmax(ev.real)].real); return v[i],u.max()/u.min()
def noclear(q,s,a,J,n=400000,seed=1):
    r=np.random.default_rng(seed); g=np.ones(n,bool); B=np.zeros(n); since=np.zeros(n,int); d=1-a
    for t in range(300):
        c=np.where(g,q,s); g=r.random(n)>=c; B=np.maximum(0,B+d-g*1.0); since=np.where(B>1e-12,since+1,0)
    return [(since>=j).mean() for j in J]
for q,ratio in ((7/1490,1.0),(.02,1.16),(.05,1.38),(.10,1.66)):
    s=1-7/16; a=1-1/ratio; cl=q/(q+1-s); b,k=rate(q,s,a); J=(5,10,20,30); act=noclear(q,s,a,J) if a>0 else [float('nan')]*4; print('  q=%.4f slots per box %.2f: spare share %.3f, closed share %.3f -> %s'%(q,ratio,a,cl,'decay per day %.3f, bound %s, simulated %s'%(b,['%.4f'%min(1,k*b**j/(1-b)) for j in J],['%.4f'%v for v in act]) if a>cl else 'condition fails: no guaranteed clearing'))
