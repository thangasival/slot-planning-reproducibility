import json, sys, numpy as np, time; from planners import *; from ports import *
Q=[7/1490,.01,.02,.05,.10]
def one(port,q,seed,**kw):
    I=generate(port,(q,1-7/16),seed,**kw); t0=time.time(); P=plan(I); E=judge(I,P['x']); base=E.real; D=I.d.sum(); r=dict(port=port,q=q,seed=seed,cost=base,se=E.real_se,gap=base/P['lb']-1,gain=E.gain/base,gain_se=E.gain_se/base,costerr=E.costerr/base,spread=P['spread'],sec=P['sec'],slots=P['x'].sum()/D,wait=E.boxdays/D,premium=E.premium/D,left=E.left/D,nodes=E.nodes,x=list(np.round(P['x'],1)),ready=list(np.round(I.d.sum(1),1)))
    for nm,f in (('need_first',need_first),('two_stage',two_stage),('ignore',ignore),('buffer',buffer)):
        t=time.time(); x=f(I); F=judge(I,x); r[nm]=F.real/base-1; r[nm+'_slots']=x.sum()/D; r[nm+'_sec']=time.time()-t
        if nm in('need_first','two_stage'): r[nm+'_moved']=np.abs(x/x.sum()-P['x']/P['x'].sum()).sum()/2
    r['total_sec']=time.time()-t0; return r
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; jobs=[(p,q,s) for s in range(1,11) for q in Q for p in PORTS]
    with open(out,'a') as f:
        for i,j in enumerate(jobs):
            if i%parts==part: r=one(*j); f.write(json.dumps(r)+'\n'); f.flush()
