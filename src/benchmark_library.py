"""Writes the 60 general instances with our plan, its cost and the lower bound, for comparison with other methods."""
import sys,json; from benchmark import *
if __name__=="__main__":
    part,parts,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    with open(out,'a') as o:
        for i,(s,g) in enumerate([(s,g) for s in range(10) for g in GROUPS]):
            if i%parts!=part: continue
            I,z,f=instance(g,s); P=plan(I,z,f); E=judge(I,P['x'],z,f); l=lambda a:[float('%.10g'%v) for v in np.ravel(a)]
            o.write(json.dumps(dict(name='%s%02d'%(g,s),days=I.T,classes=I.m,ready=[l(d) for d in I.d],waiting_cost=l(I.w),provider_waiting_cost=I.lam,premium_price=I.g,premium_capacity=I.e,slot_cost=float(I.c[0]),smoothing=I.tau,closure_chance=I.q,stays_closed=I.s,no_show_chance=I.nu,demand_levels=l(z),demand_chances=l(f),plan=l(P['x']),cost=E.real,cost_se=E.real_se,lower_bound=P['lb']))+'\n'); o.flush()
