import numpy as np; from planners import *; from ports import *
y=np.loadtxt('data/tianjin_daily_arrivals_2024.csv')
for p in PORTS:
    v=[generate(p,'recorded',s).d.sum(1) for s in range(1,11)]; print(p,'generator daily cv %.2f'%np.mean([a.std()/a.mean() for a in v]))
for q in (7/1490,.01,.02,.05,.10):
    A=[]
    for a in (0,28,56):
        D=y[a:a+28]; I=Instance(D[:,None]*SHARE,WAIT,YARD,PREMIUM,.1*D.mean(),float(SLOT),q,1-7/16); P=plan(I); b=judge(I,P['x']); f=lambda x:100*(judge(I,x).real/b.real-1); A.append([f(need_first(I)),f(buffer(I)),f(D.copy()),100*(b.real/P['lb']-1),P['x'].sum()/D.sum(),need_first(I).sum()/D.sum(),100*b.gain/b.real])
    print('q %.4f need-first %.2f buffer %.2f ignore %.2f gap %.2f slots %.3f LPslots %.3f gain %.3f'%((q,)+tuple(np.mean(A,0))),'| need-first by window',np.round([r[0] for r in A],2),flush=True)
