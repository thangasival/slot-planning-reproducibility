"""Prints Table B.3 and the figures quoted in Sections 7.3 and 7.7 from the three robustness result files."""
import json,os,numpy as np
P=os.environ.get('RESULTS','results')+'/'
load=lambda f:[json.loads(l) for l in open(P+f+'.jsonl')]
def cell(R,k,f=np.median): return 100*f([r[k] for r in R])
def table():
    M,W,Z=load('misestimated'),load('whole_boxes'),load('rescaled'); Q=(.01,.02,.05,.10); o=['| Test | Plan | 1% | 2% | 5% | 10% |','|:-----|:------|--:|--:|--:|--:|']
    def row(a,b,R,k,q0=Q): o.append('| %s | %s | %s |'%(a,b,' | '.join('%.1f'%(cell([r for r in R if r['q']==q],k)+0.) if any(r['q']==q for r in R) else '–' for q in Q)))
    for i,(k,n) in enumerate((('q x0.5','half the true closure chance'),('q x0.75','three quarters of it'),('q x1.5','1.5 times it'),('q x2','twice it'),('nu 0.025','no-show chance 2.5%, true 5%'),('nu 0.1','no-show chance 10%, true 5%'))): row('Wrong inputs' if not i else '','Ours, '+n,M,k)
    row('Best single factor','Neediest-first, not scaled',[r for r in Z if r['nu']==.05],'need_first'); row('','Neediest-first, scaled',[r for r in Z if r['nu']==.05],'rescaled')
    row('Whole boxes','Neediest-first',W,'whole_need_first'); row('','Even buffer',W,'whole_buffer')
    return '\n'.join(o).replace('-0.0 ','0.0 ')
if __name__=='__main__':
    print(table()); M,W,Z=load('misestimated'),load('whole_boxes'),load('rescaled'); print(len(M),len(W),len(Z))
    rg=lambda R,k:'%s: %.2f [%.2f, %.2f]'%(k,cell(R,k),cell(R,k,min),cell(R,k,max))
    for q in (.01,.02,.05,.10):
        s=lambda R:[r for r in R if r['q']==q]; print('\nq',q); print(' ',*[rg(s(M),k) for k in M[0] if k not in('port','seed','q')],sep='\n   ')
        print(' ',*[rg(s(W),k) for k in W[0] if k not in('port','seed','q') and '_se' not in k],sep='\n   ')
        for nu in (0.,.05): print('   nu',nu,*[rg([r for r in s(Z) if r['nu']==nu],k) for k in('factor','need_first','rescaled')])
    print('largest se in whole_boxes %.2f'%max(100*v for r in W for k,v in r.items() if k.endswith('_se')))
