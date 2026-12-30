"""Section 7.3: owners who know the closure calendar. The planner of the 'Calendar known' rows of Table 6 with 400 and with 4,000 sampled calendars, judged on common histories.
Port instances with 1 to 10% closures and no no-shows, seeds 1 to 5.  usage: foresight_samples.py PART PARTS out.jsonl"""
import sys,json,os,numpy as np
from planners import *; from ports import *
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; R=[r for r in map(json.loads,open(os.environ.get('RESULTS','results')+'/certificates.jsonl')) if r['set']=='known' and r['nu']==0 and r['q']>.006 and r['seed']<=5]
    with open(out,'a') as o:
        for i,r in enumerate(R):
            if i%parts!=part: continue
            I=generate(r['port'],(r['q'],1-7/16),r['seed']); b=judge(I,np.array(r['x'])); c={n:judge(I,two_stage(I,n)).real/b.real-1 for n in (400,4000)}; o.write(json.dumps(dict(port=r['port'],q=r['q'],seed=r['seed'],loss_400=c[400],loss_4000=c[4000]))+'\n'); o.flush()
