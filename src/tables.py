"""Prints Tables 2 to 4, 6, 7 and B.1 to B.3 of the manuscript from the result files, as markdown.  python3 src/tables.py > tables.md"""
import re; from stats import *; import numpy as np; import robustness
N={'need_first':'Neediest-first linear program','ignore':'Closures ignored','buffer':'Even buffer','two_stage':'Calendar known','skip_noshows':'No-shows ignored','scaled':'No-shows ignored, then scaled','gap':'Gap of our plan to the bound','slots':'Slots per box, our plan','need_first_slots':'Slots per box, neediest-first'}
H='| No-shows | %s | 0.5% | 1% | 2% | 5% | 10% |\n|:--|:--|--:|--:|--:|--:|--:|'.replace('0.5%','0.5%%').replace(' 1%',' 1%%').replace(' 2%',' 2%%').replace(' 5%',' 5%%').replace('10%','10%%')
def block(cols,f,head):
    print(H%head)
    for nu,l in ((0,'None'),(.05,'5%'),(.14,'14%')):
        for m in cols:
            if m in sel(nu,Q[0])[0]: print('| %s | %s | %s |'%(l,N[m],' | '.join(f(m,[r[m] for r in sel(nu,q)]) for q in Q))); l=''
def rng(m,v):
    sl=m in('slots','need_first_slots'); a,b=[('%.2f' if sl else '%.1f')%abs(z*(1 if sl else 100)) for z in (min(v),max(v))]; return a if a==b else a+'–'+b
print('Table 6. Extra cost over the best plan found (%). Medians of 20 instances per cell.\n'); block(['need_first','ignore','buffer','two_stage','skip_noshows','scaled','gap'],lambda m,v:'%.1f'%abs(100*np.median(v)),'Method')
print('\nTable 4. Gap to the bound of Theorem 3(a) (%) by the cuts used. Means of four instances.\n\n| No-shows | Cuts | 1% | 2% | 5% | 10% |\n|:--|:--|--:|--:|--:|--:|')
A=[tuple(map(float,m)) for m in re.findall(r'nu ([\d.]+) q ([\d.]+) \| none ([\d.]+) share ([\d.]+) all ([\d.]+)',open(P+'ablation.txt').read())]
for nu,l in ((0,'None'),(.05,'5%')):
    for j,c in enumerate(('No cuts','Share cuts','All cuts')): print('| %s | %s | %s |'%(l,c,' | '.join('%.1f'%a[2+j] for a in A if a[0]==nu))); l=''
print('\nTable B.1. Smallest and largest values behind each median of Table 6, and slots per ready box.\n'); block(list(N),rng,'Quantity')
print('\nTable B.2. One input changed at a time, without no-shows. Means of three instances (Sydney).\n\n| Change | Loss, 2% | Gap, 2% | Slots, 2% | Loss, 10% | Gap, 10% | Slots, 10% |\n|:--|--:|--:|--:|--:|--:|--:|'); D={}
for l in open(P+'sensitivity.txt'):
    if l.startswith('closure chance'): q=l.split()[-1]
    elif '|' in l: g=lambda p:float(re.search(p+r'\s+\+?(-?[\d.]+)',l)[1]); D.setdefault(l[:35].strip(),{})[q]=(g('need-first'),g('gap'),g('slots'))
for k,d in D.items():
    if '0.02' in d and '0.10' in d: print('| %s | %.1f | %.2f | %.2f | %.1f | %.2f | %.2f |'%((k,)+d['0.02']+d['0.10']))
print('\nTable B.3. Wrong inputs, scaling and whole boxes: extra cost over our plan (%). Medians of ten instances with 5% no-shows and known demand.\n'); print(robustness.table())
import study
print('\nTable 2. Results on the 60 general instances (%).\n'); print(study.table2()); print('\nTable 3. Growth of the work.\n'); print(study.table3()); print('\nTable 7. Uncertain demand: extra cost over our plan (%).\n'); print(study.table7())
