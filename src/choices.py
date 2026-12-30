"""Section 7.6: other choice rules for the owners, and a charge for boxes left at the end that differs from the premium price.
40 port instances (two ports, five demand patterns, closure chances 1 to 10%), 5% no-shows, known demand. Every cost comes from the merged graph with 128 classes.
ours: extra cost of our plan, made for the base case, over the plan made for the changed case; neediest: extra cost of the neediest-first plan made for the changed case.
usage: choices.py PART PARTS out.jsonl"""
import sys,json,os,copy,numpy as np
from serviceorder import *; from ports import generate
CASES={'base':{},'smoothing on the expected gain':dict(gain=1),'smoothing 0.5% of the price':dict(tau=.25),'smoothing 8% of the price':dict(tau=4.),'end charge halved':dict(end=.5),'end charge doubled':dict(end=2.),'premium price doubled, end charge kept':dict(g=2.,end=.5)}
def one(r):
    I0=generate(r['port'],(r['q'],1-7/16),r['seed'],nu=r['nu']); x=np.array(r['x']); u=np.ones(1); o=dict(port=r['port'],q=r['q'],seed=r['seed'],nu=r['nu'],cases={})
    for n,c in CASES.items():
        I=copy.copy(I0); I.g=I0.g*c.get('g',1.); I.tau=I0.tau*c.get('tau',1.)*c.get('g',1.); I.end=I.g*c.get('end',1.); kw=dict(end=I.end,gain=c.get('gain',0)); y=neediest(I,u,u); x0=base_plan(I); G=Order(I,u,u,0.,**kw); k=min(np.arange(.9,2.61,.05),key=lambda a:G.solve(a*x0,1e-6)); v=best(I,u,u,0.,[x,y,k*x0],**kw)
        E=Order(I,u,u,0.,128,**kw); b=E.solve(v); res=E.residual; f=min(np.arange(.9,1.8,.01),key=lambda a:E.solve(a*y,1e-6)); D=I.d.sum(); o['cases'][n]=dict(ours=E.solve(x)/b-1,neediest=E.solve(y)/b-1,neediest_scaled=E.solve(f*y)/b-1,slots=float(v.sum()/D),slots_neediest=float(y.sum()/D),residual=res)
    return o
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; R=[r for r in map(json.loads,open(os.environ.get('RESULTS','results')+'/certificates.jsonl')) if r['set']=='known' and r['nu']==.05 and r['q']>.006 and r['seed']<=5]
    with open(out,'a') as o:
        for i,r in enumerate(R):
            if i%parts==part: o.write(json.dumps(one(r))+'\n'); o.flush()
