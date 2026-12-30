"""Tables 2, 3 and 7 and every number quoted in Sections 6.2, 6.3 and 7.5, from the stored results."""
import json,os,numpy as np
P=os.environ.get('RESULTS','results')+'/'; L=lambda f:[json.loads(l) for l in open(P+f)]
RIV=(('nelder_mead','Nelder–Mead'),('powell','Powell'),('lbfgsb','L-BFGS-B'),('diff_evolution','Differential evolution'),('cma_es','CMA-ES')); QS=(.01,.02,.05,.10)
md=lambda R,k:100*float(np.median([r[k] for r in R])); mx=lambda R,k:100*float(max(r[k] for r in R)); mn=lambda R,k:100*float(min(r[k] for r in R)); f1=lambda v:('%.1f'%(v+0.)).replace('-0.0','0.0'); f2=lambda v:('%.2f'%(v+0.)).replace('-0.00','0.00')
def hind(): return {(r['group'],r['seed']):r['hindsight'] for r in L('benchmark_rounds.jsonl')}
def table2():
    B=L('benchmark.jsonl'); H=hind(); G=[g for g in 'ABCDEF']; S={g:[r for r in B if r['group']==g] for g in G}; o=['| Group | A | B | C | D | E | F | All |','|:------|--:|--:|--:|--:|--:|--:|--:|']
    row=lambda n,f:o.append('| %s | %s |'%(n,' | '.join(f(S[g]) for g in G)+' | '+f(B)))
    o.append('| Days / classes / demand levels | '+' | '.join('%d/%d/%d'%(S[g][0]['T'],S[g][0]['m'],S[g][0]['J']) for g in G)+' | |')
    row('*Gap to lower bound*, median',lambda R:f1(md(R,'gap'))); row('*Gap to lower bound*, largest',lambda R:f1(mx(R,'gap')))
    row('No-closure plan',lambda R:f1(md(R,'no_closures'))); row('No-closure plan times best factor',lambda R:f1(md(R,'start'))); row('Neediest-first',lambda R:f1(md(R,'neediest'))); row('– the same, largest',lambda R:f1(mx(R,'neediest'))); row('– best round in hindsight',lambda R:f1(100*np.median([H[r['group'],r['seed']] for r in R]))); row('– hindsight, largest',lambda R:f1(100*max(H[r['group'],r['seed']] for r in R))); row('Neediest-first times best factor',lambda R:f1(md(R,'neediest_scaled')))
    for k,n in RIV: row(n,lambda R,k=k:f2(md(R,k)))
    row('Plan evaluations',lambda R:'{:,.0f}'.format(np.median([r['evals'] for r in R]))); row('Seconds, total',lambda R:'%.0f'%np.median([r['sec'] for r in R])); row('Seconds, search only',lambda R:'%.0f'%np.median([r['search_sec'] for r in R]))
    return '\n'.join(o)
def table3():
    S=json.load(open(P+'scaling.json')); E=[r for r in S if r['kind']=='evaluation']; A=[r for r in S if r['kind']=='plan']; o=['| Varied | Value | Nodes | Pass (ms) | Evaluation (ms) | (LB) rows | (LB) (s) | Plan (s) | Gap (%) |','|:---|--:|--:|--:|--:|--:|--:|--:|--:|']; N=dict(T='Days $T$',K='Merging classes $K$',J='Demand levels $J$',m='Customer classes $m$')
    for v in 'TKJm':
        for i,r in enumerate([r for r in E if r['vary']==v]):
            q=dict(T=28,m=3,J=3); q.update({v:r['value']}); p=[a for a in A if v!='K' and all(a[k]==q[k] for k in q)]
            o.append('| %s | %d | %s | %s | %s | %s |'%(N[v] if i==0 else '',r['value'],'{:,.0f}'.format(r['nodes']),'%.2f'%r['ms_per_pass'],'%.1f'%r['ms'],' | '.join(('{:,.0f}'.format(p[0]['lp_rows']),'%.1f'%p[0]['lp_sec'],'%.0f'%p[0]['sec'],'%.1f'%(100*p[0]['gap']))) if p else '– | – | – | –'))
    return '\n'.join(o)
def table7():
    U=L('uncertain.jsonl'); o=['| Demand noise | Plan | 1% | 2% | 5% | 10% |','|:-----|:------|--:|--:|--:|--:|']
    for cv in (.2,.4):
        R=lambda q:[r for r in U if r['q']==q and r['cv']==cv]
        for i,(k,n) in enumerate((('known','Ours, given only the forecast'),('known_scaled','– times best factor'),('neediest','Neediest-first'),('neediest_scaled','– times best factor'),('simple','No-closure plan'),('simple_scaled','– times best factor'),('gap','*Gap of our plan to the bound*'))):
            o.append('| %s | %s | %s |'%('%d%%'%(100*cv) if i==0 else '',n,' | '.join(f1(md(R(q),k)) for q in QS)))
    return '\n'.join(o)
def rng(v,f): a,b=f(min(v)),f(max(v)); return a,b
def numbers():
    B,U,S=L('benchmark.jsonl'),L('uncertain.jsonl'),json.load(open(P+'scaling.json')); g=lambda c:[r for r in B if r['group']==c]; u=lambda q,cv:[r for r in U if r['q']==q and (cv is None or r['cv']==cv)]; cells=[(q,cv) for q in QS for cv in (.2,.4)]; n={}
    n.update(ben_gap_med=f1(md(B,'gap')),ben_gap_max=f1(mx(B,'gap')),ben_gain_max=f1(mx(B,'gain')),ben_nf_med=f1(md(B,'neediest')),ben_nf_max='%.0f'%(100*max(hind().values())),ben_nfh_med=f1(100*float(np.median(list(hind().values())))),ben_nf_own_max='%.0f'%mx(B,'neediest'),ben_nfs_med=f1(md(B,'neediest_scaled')),ben_nfs_max=f1(mx(B,'neediest_scaled')),ben_nc_med='%.0f'%md(B,'no_closures'),ben_start_med=f1(md(B,'start')),ben_start_max=f1(mx(B,'start')),ben_sec_A='%.0f'%np.median([r['sec'] for r in g('A')]),ben_sec_F='%.0f'%np.median([r['sec'] for r in g('F')]))
    m=[md(B,k) for k,_ in RIV]; n.update(ben_riv_lo=f2(min(m)),ben_riv_hi=f2(max(m)),ben_riv=f1(max(max(m),.1)),ben_riv_max=f1(max(mx(B,k) for k,_ in RIV)),ben_riv_best=f1(-min(mn(B,k) for k,_ in RIV)))
    for a,k in (('nf','neediest'),('kn','known'),('gap','gap'),('nfs','neediest_scaled')): n['unc_%s_lo'%a],n['unc_%s_hi'%a]=rng([md(u(q,c),k) for q,c in cells],f1)
    n['unc_sec']='%.0f'%np.median([r['sec'] for r in U]); n['unc_sis1']=f1(max(md(u(.01,c),'simple_scaled') for c in (.2,.4))); a,b=sorted(md(u(.10,c),'simple_scaled') for c in (.2,.4)); n['unc_sis10']='%s–%s'%(f1(a),f1(b)); n['unc_best']=f1(max(0,-min(mn(U,k) for k in ('known_scaled','neediest_scaled','simple_scaled'))))
    for c,t in ((.2,'slots20'),(.4,'slots40')):
        for q in QS: n['%s_%d'%(t,round(100*q))]='%.2f'%np.median([r['slots'] for r in u(q,c)])
    for q in QS: n['slots0_%d'%round(100*q)]='%.2f'%np.median([r['slots_known'] for r in u(q,None)])
    n['out_lo'],n['out_hi']=f1(mn(U,'outside_cost')),f1(mx(U,'outside_cost')); n['fac20'],n['fac20b']=('%.2f'%np.median([r['factor_neediest'] for r in u(q,.2)]) for q in (.02,.10))
    E=[r for r in S if r['kind']=='evaluation']; it=[r['iterations'] for r in E]; n['it_lo'],n['it_hi']='%.0f'%min(it),'%.0f'%max(it); p=lambda T:[r for r in S if r['kind']=='plan' and (r['T'],r['m'],r['J'])==(T,3,3)][0]; n['lp_T']='%.1f'%(p(56)['lp_sec']/p(28)['lp_sec'])
    t={r['T']:r for r in S if r['kind']=='tree'}; n.update(tree_sec='%.1f'%t[20]['tree_sec'],merged_ms='%.1f'%(1e3*t[20]['merged_sec']),tree_err='%.3f'%abs(100*t[20]['cost_error']),tree_lp='%.1f'%t[12]['tree_lp_sec'],merged_lp='%.1f'%t[12]['merged_lp_sec'],bound_loss='%.2f'%(100*t[12]['merged_bound_loss']))
    return n
if __name__=='__main__':
    print(table2(),'\n'); print(table3(),'\n'); print(table7(),'\n'); print(json.dumps(numbers(),indent=0)); U=L('uncertain.jsonl')
    for k in ('known','known_scaled','neediest','neediest_scaled','simple','simple_scaled'): print('outside',k,[(q,cv,round(md([r for r in U if r['q']==q and r['cv']==cv],'outside_'+k),2),round(mn([r for r in U if r['q']==q and r['cv']==cv],'outside_'+k),2)) for q in QS for cv in (.2,.4)])
