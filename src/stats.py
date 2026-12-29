"""Loads the 300 instances behind Tables 6 and B.1 and Figure 3."""
import csv,os,numpy as np
P=os.environ.get('RESULTS','results')+'/'
A=[{k:(float(v) if k!='port' else v) for k,v in r.items()} for r in csv.DictReader(open(P+'main_100_instances.csv'))]
for r in A: r['nu']=0.
B=[{k:(float(v) if k!='port' else v) for k,v in r.items()} for r in csv.DictReader(open(P+'noshow_200_instances.csv'))]
R=A+B; Q=sorted({r['q'] for r in R})
def sel(nu,q): return [r for r in R if r['nu']==nu and r['q']==q]
if __name__=='__main__':
    for nu in (0,.05,.14):
        for m in ['need_first','ignore','buffer','two_stage','skip_noshows','scaled','slots','need_first_slots','gap','gain']:
            o=[]
            for q in Q:
                s=[r[m] for r in sel(nu,q) if m in r]
                if s: f=1 if 'slots' in m and m!='skip_noshows' else 100; o.append('%.2f [%.2f,%.2f]'%tuple(f*np.array([np.median(s),min(s),max(s)])))
            if o: print(nu,m,' | '.join(o))
    hi=[r for r in R if r['q']>=.02]; print(len(hi),'need_first>0 in',sum(r['need_first']>.001 for r in hi),'min %.4f max %.4f'%(min(r['need_first'] for r in hi),max(r['need_first'] for r in hi)))
    print('max gap',max(r['gap'] for r in R),'min gap',min(r['gap'] for r in R),'max gain',max(r['gain'] for r in R),'spread',max(r['spread'] for r in R),'sec',min(r['sec'] for r in R),max(r['sec'] for r in R),np.median([r['sec'] for r in R]))
    print('any rival better?',min(r[m] for r in R for m in ['need_first','ignore','buffer']+(['two_stage'] if 'two_stage' in r else ['skip_noshows','scaled'])))
    lo=[r for r in R if r['q']<.02 and r['q']<.006]; print('q .5% need_first max',max(r['need_first'] for r in lo),'gap-exceeds:',sum(r['need_first']>r['gap'] for r in hi),'of',len(hi))
