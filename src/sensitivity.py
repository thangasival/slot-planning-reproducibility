import numpy as np, sys, json; from planners import *; from ports import *; from demand import certificate
base=dict(q=.02,s=1-7/16)
def run(lab,q,s,**kw):
    A=[]
    for seed in (1,2,3):
        I=generate('Sydney',(q,s),seed,**kw); P=plan(I,rounds=1); E=judge(I,P['x']); b=E.real; A.append([judge(I,need_first(I)).real/b-1,judge(I,two_stage(I)).real/b-1,judge(I,I.d.sum(1)).real/b-1,judge(I,buffer(I)).real/b-1,certificate(I,P),P['x'].sum()/I.d.sum(),E.premium/I.d.sum()])
    m=100*np.mean(A,0); print('%-34s need-first %+6.2f%% | calendar known %+5.2f%% | ignore %+6.2f%% | even buffer %+5.2f%% | gap %4.2f%% | slots %.2f premium %.1f%%'%(lab,m[0],m[1],m[2],m[3],m[4],m[5]/100,m[6]),flush=True)
for q in [float(a) for a in sys.argv[1:]]:
    print('closure chance %.2f'%q); s=1-7/16
    run('base',q,s)
    run('closures last longer (s=.8)',q,.8); run('closures last one day (s=0)',q,0.)
    for e in (0,.05,.2,.4): run('premium capacity %d%%'%(100*e),q,s,premium_share=e)
    run('premium price x2',q,s,g=208.); run('premium price x4',q,s,g=416.)
    run('slot cost 33',q,s,c=33.); run('slot cost 132',q,s,c=132.)
    run('yard cost 50',q,s,lam=50.)
    run('urgent share 40/30/30',q,s,share=np.array([.4,.3,.3])); run('urgent share 10/20/70',q,s,share=np.array([.1,.2,.7]))
