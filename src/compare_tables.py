"""Compares two sets of tables number by number.  python3 src/compare_tables.py results/tables.md rerun/tables.md
Run times and Table 3 depend on the machine and are listed, not checked. Other numbers may differ by 0.1 or 2%, whichever is larger."""
import re,sys
a,b=(open(f).read().split('\n') for f in sys.argv[1:3]); bad=timed=n=0; tab=''
if len(a)!=len(b): sys.exit('different number of lines: %d and %d'%(len(a),len(b)))
num=lambda l:[float(x.replace(',','')) for x in re.findall(r'(?<![A-Za-z])-?\d[\d,]*\.?\d*',l)]
for x,y in zip(a,b):
    if x.startswith('Table'): tab=x
    if x==y: continue
    u,v=num(x),num(y)
    if tab.startswith('Table 3') or 'econds' in x: timed+=1; continue
    if len(u)!=len(v) or any(abs(p-q)>max(.1001,.02*abs(p)) for p,q in zip(u,v)): bad+=1; print(tab[:9],'\n  stored',x,'\n  rerun ',y)
    else: n+=1
print('%d lines differ beyond the tolerance, %d within it, %d lines with run times not compared'%(bad,n,timed)); sys.exit(bad>0)
