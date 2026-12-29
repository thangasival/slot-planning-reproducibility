"""Checks the package.  python3 src/verify.py          every number quoted in the text, from the stored results (seconds)
                       python3 src/verify.py solve    also recomputes six instances from scratch and compares them with the stored results (about 3 minutes)"""
import csv,json,sys,time,numpy as np; from stats import *
bad=0
def ok(name,got,want,tol):
    global bad; good=bool(np.all(np.abs(np.asarray(got,float)-np.asarray(want,float))<=tol)); bad+=not good; print(('ok    ' if good else 'FAIL  ')+name,np.round(got,4).tolist() if np.ndim(got) else round(float(got),4))
hi=[r for r in R if r['q']>=.02]; med=lambda nu,m:np.array([np.median([r[m] for r in sel(nu,q)]) for q in Q]); ng=(4,)
ok('300 instances',len(R),300,0)
ok('neediest-first loss, range over 180 cases (%)',[100*min(r['need_first'] for r in hi),100*max(r['need_first'] for r in hi)],[2.1,5.4],.05)
ok('cases where that loss exceeds our certified gap',sum(r['need_first']>r['gap'] for r in hi),180,0)
ok('same loss, best round chosen with hindsight (%)',[100*min(r['need_first_best_round'] for r in hi),100*max(r['need_first_best_round'] for r in hi)],[1.9,3.4],.05)
ok('median loss in dollars at 2% closures',[np.median([r['cost']*r['need_first'] for r in sel(n,Q[2])])/1000 for n in (0.,.05)],[56,57],.6)
ok('certified gap, range (%)',[100*min(r['gap'] for r in R),100*max(r['gap'] for r in R)],[.9,3.6],.05)
ok('owners gain bound, largest (%)',100*max(r['gain'] for r in R),.034,.0006)
ok('spread of the three starts, largest (%)',100*max(r['spread'] for r in R),.13,.005)
ok('no-shows ignored at 5% (%)',(100*med(.05,'skip_noshows'))[[0,4]],[7.3,.4],.05)
ok('best slots per box, no no-shows',med(0.,'slots'),[1,1.06,1.16,1.38,1.66],.0051)
ok('best slots per box, 5% no-shows',med(.05,'slots'),[1.05,1.11,1.21,1.44,1.72],.0051)
ok('best slots per box, 14% no-shows',med(.14,'slots'),[1.16,1.22,1.32,1.56,1.86],.0051)
ok('no method beats our plan by more than noise (%)',100*min(r[m] for r in R for m in('need_first','ignore','buffer')),0,.001)
import json,os
J=lambda f:[json.loads(l) for l in open(os.environ.get('RESULTS','results')+'/'+f+'.jsonl')]; QR=(.01,.02,.05,.10); md=lambda S,k,f=lambda r:True:[100*np.median([k(r) for r in S if r['q']==q and f(r)]) for q in QR]
M,X,Z=J('misestimated'),J('whole_boxes'),J('rescaled')
ok('best factor for the neediest-first plan, medians (%)',md(Z,lambda r:r['factor'],lambda r:r['nu']==.05),[103,108,114,118],.6)
ok('share of its loss that the factor removes (%), from 2% closures',md(Z,lambda r:1-r['rescaled']/r['need_first'])[1:],[54,70,80],2)
ok('closure chance halved, doubled (%)',md(M,lambda r:r['q x0.5'])+md(M,lambda r:r['q x2']),[1.5,2.1,3.5,4.6,2.0,2.8,3.9,4.8],.051)
ok('whole boxes: cost against the model, extremes (%)',[100*min(r['whole_cost'] for r in X),100*max(r['whole_cost'] for r in X)],[0,0],1)
import study; S=study.numbers(); nk=lambda *k:[float(S[i]) for i in k]
ok('general instances: gap median and largest, neediest-first median, hindsight median and largest (%)',nk('ben_gap_med','ben_gap_max','ben_nf_med','ben_nfh_med','ben_nf_max'),[1.4,8.7,2.3,1.8,22],.051)
ok('standard searches against ours: medians, largest, best (%)',nk('ben_riv_lo','ben_riv_hi','ben_riv_max','ben_riv_best'),[0,.08,1.7,.1],.0051)
ok('uncertain demand: neediest-first, its best factor, forecast only, gap (%)',nk('unc_nf_lo','unc_nf_hi','unc_nfs_hi','unc_kn_lo','unc_kn_hi','unc_gap_lo','unc_gap_hi'),[1.6,4.8,.6,.6,20.4,1.4,2.4],.051)
ok('uncertain demand: best scaled rival against ours, 80 instances (%)',nk('unc_best'),[0],.001)
V=J('certificates'); ok('certificates: plans whose choices meet the conditions of Theorem 3(b)',sum(r['order']<=0 and r['eager']<1e-12 for r in V),440,0); ok('what the slack of Theorem 3(b) adds to the gap, largest (points)',100*max(r['gap']-r['plain_gap'] for r in V),.31,.006); ok('owners gain bound on general instances, largest (%)',100*max(r['gain'] for r in V),.13,.0006)
W=J('accuracy_wide'); wm=lambda p,k,v,q='error':np.median([r[q] for r in W if (r['part'],r['kind'],r['value'])==(p,k,v)]); ok('merging rules: 64 classes and 12 days, error (%) and states',[wm(1,'classes',64),wm(1,'memory',12),wm(1,'classes',64,'states')/1000,wm(1,'memory',12,'states')/1000],[.010,.66,2.08,73.7],.03); ok('merging rules, uncertain demand: 64 classes, 5 days, error (%)',[wm(2,'classes',64),wm(2,'memory',5)],[.003,.11],.0051)
y=np.loadtxt('data/tianjin_daily_arrivals_2024.csv'); d=np.arange(len(y))%7; ok('Tianjin arrivals around weekday averages, variation (%)',100*(y/np.array([y[d==k].mean() for k in range(7)])[d]).std(),35,.6)
if 'solve' in sys.argv:
    from planners import *; from ports import generate
    for k in (4,45,96,120,215,290):
        r=R[k]; t=time.time(); I=generate(r['port'],(r['q'],1-7/16),int(r['seed']),nu=r['nu']); p=plan(I); E=judge(I,p['x']); b=E.real
        ok('%s q=%.3f no-shows=%.2f seed %d: cost ratio, gap, neediest-first loss (%.0f s)'%(r['port'],r['q'],r['nu'],r['seed'],time.time()-t),[b/r['cost'],b/p['lb']-1,judge(I,need_first(I)).real/b-1],[1,r['plain_gap'],r['need_first']],2e-4)
print('ALL CHECKS PASSED' if not bad else '%d CHECKS FAILED'%bad); sys.exit(bad>0)
