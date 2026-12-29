"""Turn raw run logs into the two instance tables.  python3 src/collect.py RAWDIR OUTDIR
RAWDIR holds main*.jsonl (experiments.py) and noshow*.jsonl (noshow.py)."""
import csv,glob,json,os,sys
raw,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True)
for pat,name in (('main*.jsonl','main_100_instances.csv'),('noshow*.jsonl','noshow_200_instances.csv')):
    R=[json.loads(l) for f in sorted(glob.glob(os.path.join(raw,pat))) for l in open(f)]
    if not R: print('no',pat); continue
    R.sort(key=lambda r:(r.get('nu',0),r['q'],r['port'],r['seed'])); R=[{k:v for k,v in r.items() if k not in('x','ready')} for r in R]
    with open(os.path.join(out,name),'w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    print(name,len(R),'instances')
