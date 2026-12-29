"""Recomputes the plans shown in Figure 4 (Sydney, seed 1, 2% closure chance, 5% no-shows) and stores them."""
import csv,sys; from planners import plan,need_first; from ports import generate
I=generate('Sydney',(.02,1-7/16),1,nu=.05); p=plan(I)['x']; n=need_first(I); d=I.d.sum(1)
with open(sys.argv[1] if len(sys.argv)>1 else 'results/figure3_plans.csv','w',newline='') as f: w=csv.writer(f); w.writerow(['day','boxes_becoming_ready','slots_best_plan','slots_neediest_first']); [w.writerow([t+1,round(d[t],6),round(p[t],6),round(n[t],6)]) for t in range(I.T)]
