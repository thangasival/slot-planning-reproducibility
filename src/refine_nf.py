"""Neediest-first linear program for all 300 instances: loss of its own best round, and the smallest loss of any round (chosen with hindsight)."""
import csv,os,sys,json; from planners import *; from ports import *
P=os.environ.get('RESULTS','results')+'/'
R=[dict(r,nu=0.) for r in csv.DictReader(open(P+'main_100_instances.csv'))]+list(csv.DictReader(open(P+'noshow_200_instances.csv')))
if __name__=="__main__":
    a,b=int(sys.argv[1]),int(sys.argv[2])
    with open(sys.argv[3],'w') as f:
        for i,r in enumerate(R):
            if i%b!=a: continue
            I=generate(r['port'],(float(r['q']),1-7/16),int(float(r['seed'])),nu=float(r['nu'])); X,V=need_first_all(I); D=I.d.sum(); z=[judge(I,x).real/float(r['cost'])-1 for x in X]; k=int(np.argmin(V))
            f.write(json.dumps(dict(port=r['port'],q=float(r['q']),nu=float(r['nu']),seed=int(float(r['seed'])),loss=z[k],best=min(z),slots=X[k].sum()/D,losses=z,own=list(V)))+'\n'); f.flush()
