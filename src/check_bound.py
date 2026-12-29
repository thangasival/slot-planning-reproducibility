"""The lower bound must hold for every plan on every merge graph: 240 random plans and instances, each on graphs built for a different plan."""
import numpy as np, time, sys; from slots import *; from lowerbound import *; from ports import *
NU=float(sys.argv[1]) if len(sys.argv)>1 else 0.; r=np.random.default_rng(11); t0=time.time(); viol=0; margins=[]; n=0
for i in range(240):
    T=int(r.integers(5,15)); mixvar=i%4==3; port=('Sydney','Melbourne')[i%2]; q=r.uniform(.003,.25); s=r.uniform(.2,.7); w=np.sort(r.uniform(15,320,3))[::-1]+np.array([4,2,0]); g=r.uniform(60,250); e=r.choice([0,.03,.1,.3]); sh=r.dirichlet([2,2,2])
    I=generate(port,(q,s),i,nu=NU*(i%5+1)/5,T=T,premium_share=e,w=w,g=g,lam=r.uniform(0,60),c=r.uniform(20,120),share=sh)
    if mixvar: d=I.d*r.uniform(.4,1.6,I.d.shape); I=I.but(d=d)
    x=I.d.sum(1)*r.uniform(.2,2,T); y=I.d.sum(1)*r.uniform(.5,1.8,T); F=Graph(I,floor=0,L=T,M=9); z=F.solve(x,1e-9,20000); assert F.residual<1e-8
    H=Graph(I,floor=1,M=int(r.integers(2,6))); H.solve(y); gr=H.graph() if i%3 else merge_graph(I,int(r.integers(1,5))); o=lower_bound(I,gr,plan=x); margins.append(z/o['safe']-1); viol+=o['safe']>z*(1+1e-9); n+=1
print('%d random plans on graphs built for other plans: %d violations, smallest margin %.2e, median margin %.1f%%, %.0fs'%(n,viol,min(margins),100*np.median(margins),time.time()-t0))
print('horizon: same accuracy setting (64 classes), plan searched on 28 days and repeated pattern scaled')
for reg,k in (('recorded',1.),('strained',1.2),('severe',1.7)):
    for T in (28,56,84,112):
        I=generate('Sydney',reg,1,T=T); x=I.d.sum(1)*k; A=Graph(I,floor=1,M=7); t=time.time(); A.solve(x); t1=time.time()-t; A.certify(20000); print('  %-8s T=%3d nodes %6d per day %4.0f  %.3fs  realised-predicted %+.4f%% +- %.4f | owners gain at most %.3f%% +- %.3f | guaranteed cost error %.2f%%'%(reg,T,A.nodes,A.nodes/T,t1,100*(A.real/A.cost-1),100*A.real_se/A.real,100*A.gain/A.real,100*A.gain_se/A.real,100*A.costerr/A.cost))
