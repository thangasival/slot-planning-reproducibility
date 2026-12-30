"""Puts the certified gaps of certificates.jsonl (Theorem 3(b)) into the result files; the gap to the bound of part (a) is kept as plain_gap.  python3 src/apply_certificates.py DIR"""
import sys,json,csv
P=sys.argv[1]+'/'; C=[json.loads(l) for l in open(P+'certificates.jsonl')]; k3=lambda r:(r['port'],int(r['seed']),round(float(r['q']),6))
G={(r['group'],r['seed']):r for r in C if r['set']=='general'}; U={k3(r)+(r['cv'],):r for r in C if r['set']=='uncertain'}; M={k3(r)+(float(r['nu']),):r for r in C if r['set']=='known'}
def put(r,c): assert abs(c['cost']/float(r['cost'])-1)<2e-3,(r,c['cost']); r.setdefault('plain_gap',r['gap']); r['gap']=c['gap']; r['gain']=c['gain']; return r
for f,key in (('benchmark.jsonl',lambda r:G[r['group'],r['seed']]),('uncertain.jsonl',lambda r:U[k3(r)+(r['cv'],)])):
    R=[put(r,key(r)) for r in map(json.loads,open(P+f))]; open(P+f,'w').write(''.join(json.dumps(r)+'\n' for r in R)); print(f,len(R))
B={k3(r)+(float(r['nu']),):r['best'] for r in map(json.loads,open(P+'neediest_first_rounds.jsonl'))}   # best round with hindsight, from refine_nf.py
for f in ('main_100_instances.csv','noshow_200_instances.csv'):
    R=[put(r,M[k3(r)+(float(r.get('nu') or 0),)]) for r in csv.DictReader(open(P+f))]
    for r in R: r['need_first_best_round']=B[k3(r)+(float(r.get('nu') or 0),)]
    w=csv.DictWriter(open(P+f,'w',newline=''),fieldnames=list(R[0])); w.writeheader(); w.writerows(R); print(f,len(R))
