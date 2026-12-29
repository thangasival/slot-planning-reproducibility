"""The main comparison with no-shows. 5%: Lyttelton (182 missed of 3,336 kept slots) and Virginia (4.0%). 14%: Los Angeles, 23 Dec 2026 (booked minus fulfilled; may include late cancellations, so an upper case)."""
import json, sys, numpy as np, time; from planners import *; from ports import *; from experiments import Q
METHODS=dict(need_first=need_first,ignore=ignore,buffer=buffer)
def one(port,q,seed,nu):
    I=generate(port,(q,1-7/16),seed,nu=nu); P=plan(I); E=judge(I,P['x']); b=E.real; D=I.d.sum(); r=dict(port=port,q=q,seed=seed,nu=nu,cost=b,gap=b/P['lb']-1,gain=E.gain/b,spread=P['spread'],sec=P['sec'],slots=P['x'].sum()/D,wait=E.boxdays/D,premium=E.premium/D,left=E.left/D)
    x0=skip_noshows(I); plans={k:f(I) for k,f in METHODS.items()}; plans.update(skip_noshows=x0,scaled=scaled(I,x0))
    for k,x in plans.items(): r[k]=judge(I,x).real/b-1; r[k+'_slots']=x.sum()/D
    return r
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; jobs=[(p,q,s,nu) for s in range(1,11) for nu in (.05,.14) for q in Q for p in PORTS]
    with open(out,'a') as f:
        for i,j in enumerate(jobs):
            if i%parts==part: f.write(json.dumps(one(*j))+'\n'); f.flush()
