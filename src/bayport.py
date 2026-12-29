import csv,numpy as np
from datetime import datetime as D
from planners import *; from ports import *
R=list(csv.DictReader(open('data/bayport_calls.csv'))); z=D(2026,12,28); T=21
P=PORTS['Sydney']; u=P['used']; tot=sum(u.values()); keep={5:min(1,7*u['sat']/tot),6:min(1,7*u['sun']/tot)}; vol,_=volume('Sydney')
def ready(pw):
    y=np.zeros(T+14)
    for r in R:
        day=(D.fromisoformat(r['start_work'] or r['eta'])-z).days
        for l,f in enumerate(LAG):
            t=day+l; b=f*float(r['length_ft'])**pw; k=keep.get(t%7,1.)
            for tt,bb in ((t,b*k),(t+7-t%7,b*(1-k))):
                if 0<=tt<T: y[tt]+=bb
    y=y[:T]; return y*vol*T/7/y.sum()
for pw in (0,3):
    y=ready(pw); print('size~length^%d'%pw,'cv %.2f'%(y.std()/y.mean()),'by week',np.round(y.reshape(3,7).sum(1)),'days',np.round(y).astype(int))
    for q in (7/1490,.01,.02,.05,.10):
        I=Instance(y[:,None]*SHARE,WAIT,YARD,PREMIUM,.1*vol/7,float(SLOT),q,1-7/16); p=plan(I); b=judge(I,p['x']); f=lambda x:100*(judge(I,x).real/b.real-1)
        print('q %.4f need-first %.2f buffer %.2f ignore %.2f gap %.2f slots %.3f LP %.3f'%(q,f(need_first(I)),f(buffer(I)),f(I.d.sum(1)),100*(b.real/p['lb']-1),p['x'].sum()/y.sum(),need_first(I).sum()/y.sum()),flush=True)
print("control: 10 random schedules, same 21 days; columns need-first, buffer, ignore, slots per box")
for q in (.01,.02,.05,.10):
    A=[]
    for s in range(1,11):
        I=generate('Sydney',(q,1-7/16),s,T=21); p=plan(I); b=judge(I,p['x']); f=lambda x:100*(judge(I,x).real/b.real-1); A.append([f(need_first(I)),f(buffer(I)),f(I.d.sum(1)),p['x'].sum()/I.d.sum()])
    A=np.array(A); print(q,'median',np.round(np.median(A,0),2),'min',np.round(A.min(0),2),'max',np.round(A.max(0),2),flush=True)
