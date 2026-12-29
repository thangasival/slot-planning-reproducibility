"""Draws Figures 1-4 of the manuscript from the result files. Needs only numpy and matplotlib.
Run from the folder that holds results/:  python3 src/figures.py   (writes figures/Figure_1..4 as PDF and PNG)"""
import sys,csv,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os; os.makedirs('figures',exist_ok=True)
# Type: STIX, the serif of the article. Color: teal blue and crimson with cool greys (pair checked for color-vision deficiency); ordered groups use one hue from light to dark.
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.edgecolor':'#455A64','text.color':'#1C262B','axes.labelcolor':'#1C262B','xtick.color':'#1C262B','ytick.color':'#1C262B'})
C=dict(a='#00739B',b='#B03A5B',g='#78909C',lo='#58A9C7',mid='#00739B',hi='#0F3547')
def save(f,n): f.savefig(f'figures/Figure_{n}.pdf',bbox_inches='tight'); f.savefig(f'figures/Figure_{n}.png',dpi=400,bbox_inches='tight'); plt.close(f)
def fig1():
    f,ax=plt.subplots(figsize=(7,3.0)); ax.set_xlim(-1,101); ax.set_ylim(0,45); ax.axis('off')
    def box(x,y,w,h,t,col): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=col,ec='#455A64',lw=.8)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=8.5,linespacing=1.25)
    def arr(p,q,t=None,tx=0,ty=0,ha='center',cs=None): ax.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color='#455A64',lw=1,shrinkA=0,shrinkB=0,connectionstyle=cs)); t and ax.text((p[0]+q[0])/2+tx,(p[1]+q[1])/2+ty,t,fontsize=8.5,ha=ha,va='center')
    box(0,24,16,12,'Boxes asking\nbacklog + newly\nready boxes','#E1EFF5'); box(24,24,13,12,'Gate open\ntoday?','#FFFFFF'); box(46,24,15,12,'Slot draw,\nblind to class\nodds $\\pi$','#E1EFF5'); box(84,24,16,12,'Pickup kept?\nmissed with\nchance $\\mu$','#FFFFFF')
    box(62,5,17,10,'Try premium?\nprice $g$, odds $\\rho$','#F5E1E8'); box(24,5,19,10,'Wait one more day\ncost $w_k$ and $\\lambda$','#ECF0F2'); box(84,5,16,8,'Box leaves','#C7E0EA')
    arr((16,30),(24,30)); arr((37,30),(46,30),'yes',0,1.8); arr((61,30),(84,30),'slot granted',0,1.8); arr((53.5,24),(65,15),'no slot',-4.6,-.4); arr((79,12.5),(87,24),'granted',-1.2,2.4,'right'); arr((92,24),(92,13),'yes',1.2,0,'left')
    arr((62,8.5),(43,8.5),'not granted\nor not tried',0,-4.0); arr((30.5,24),(30.5,15),'no',1.2,0,'left')
    ax.plot([92,92,34,34],[36,41.5,41.5,41.5],color='#455A64',lw=1); ax.plot([34,20.3,20.3],[41.5,41.5,12],color='#455A64',lw=1); ax.annotate('',(24,12),(20.3,12),arrowprops=dict(arrowstyle='-|>',color='#455A64',lw=1,shrinkA=0,shrinkB=0)); ax.text(60,43,'no-show: the slot is wasted and the box asks again',fontsize=8.5,ha='center')
    ax.plot([24,8],[7.5,7.5],color='#455A64',lw=1); ax.annotate('',(8,24),(8,7.5),arrowprops=dict(arrowstyle='-|>',color='#455A64',lw=1,shrinkA=0,shrinkB=0)); ax.text(7,15,'next day',fontsize=8.5,ha='right',va='center',rotation=90); save(f,1)
def fig2():
    from stats import sel,Q; f,ax=plt.subplots(figsize=(5.6,3.5)); x=np.arange(5)
    for nu,c,mk,l in ((0.,C['lo'],'o','no no-shows'),(.05,C['mid'],'s','5% no-shows'),(.14,C['hi'],'^','14% no-shows')):
        b=[np.median([r['slots'] for r in sel(nu,q)]) for q in Q]; n=[np.median([r['need_first_slots'] for r in sel(nu,q)]) for q in Q]
        ax.plot(x,b,'-'+mk,color=c,ms=5,lw=1.8); ax.plot(x,n,'--',color=c,lw=1.2); ax.text(4.1,b[-1]+(.012 if nu==.05 else -.012 if nu==0 else 0),l,va='center',fontsize=9.5)
    for v,l in ((1.70,'Sydney 1.70'),(1.38,'Melbourne 1.38'),(1.25,'Lyttelton 1.25')): ax.axhline(v,color=C['g'],lw=.8,ls=':',xmax=.79); ax.text(-.12,v+.012,l,color='#455A64',fontsize=8.7,va='bottom')
    ax.plot([],[],'-',color='#1C262B',lw=1.8,label='best plan found'); ax.plot([],[],'--',color='#1C262B',lw=1.2,label='neediest-first linear program'); ax.plot([],[],':',color=C['g'],lw=1,label='slots offered per slot used, published'); ax.legend(frameon=False,fontsize=8.7,loc='upper left',bbox_to_anchor=(0,1.17),ncol=3,columnspacing=1.1,handlelength=2.1)
    ax.set_xticks(x,['0.5%','1%','2%','5%','10%']); ax.set_xlim(-.15,5.05); ax.set_ylim(.95,1.95); ax.set_xlabel('Chance that an open gate closes the next day'); ax.set_ylabel('Slots offered per ready box'); save(f,3)
def fig4():
    """Figure 2: merging rules by size of the graph (known demand), and against the full tree (uncertain demand); lines are medians, bands the middle 80% of cases"""
    import json; R=[json.loads(l) for l in open('results/accuracy_wide.jsonl')]; f,axs=plt.subplots(1,3,figsize=(7.4,2.75)); col=dict(memory=C['b'],classes=C['a'])
    for ax,part,xk,yk in ((axs[0],1,'states','error'),(axs[1],1,'states','gain'),(axs[2],2,'states','error')):
        for kind in ('memory','classes'):
            S=[r for r in R if r['part']==part and r['kind']==kind]; V=sorted({r['value'] for r in S}); g=[[r for r in S if r['value']==v] for v in V]; x=[np.median([r[xk] for r in a]) for a in g]; q=np.array([np.percentile([max(r[yk],1e-6) for r in a],(10,50,90)) for a in g])
            ax.fill_between(x,q[:,0],q[:,2],color=col[kind],alpha=.15,lw=0); ax.loglog(x,q[:,1],'-o',color=col[kind],ms=3.5,lw=1.4)
            for k in (0,len(V)-1): ax.annotate(str(V[k]),(x[k],q[k,1]),textcoords='offset points',xytext=(4,4),fontsize=8.3)
        ax.grid(True,which='major',color='#E3E9EC',lw=.6); ax.set_axisbelow(True); ax.tick_params(labelsize=8); ax.set_xlabel('Time per evaluation (ms)' if xk=='ms' else 'States in the graph',fontsize=9.5)
    for ax,t in zip(axs,('(a) Cost error (%),\nknown demand',"(b) Bound on owners' gain (%),\nknown demand",'(c) Cost error (%),\nuncertain demand')): ax.set_title(t,fontsize=9.9,loc='left')
    axs[0].plot([],[],'-o',color=C['b'],ms=3.5,label='last days remembered'); axs[0].plot([],[],'-o',color=C['a'],ms=3.5,label='backlog classes'); f.legend(*axs[0].get_legend_handles_labels(),frameon=False,fontsize=9.4,loc='lower center',ncol=2,bbox_to_anchor=(.5,-.07)); f.tight_layout(); save(f,2)
def fig3():
    Z=list(csv.DictReader(open('results/figure3_plans.csv'))); d,p,n=[np.array([float(r[k]) for r in Z]) for k in ('boxes_becoming_ready','slots_best_plan','slots_neediest_first')]; t=np.arange(1,29); f,ax=plt.subplots(figsize=(6.8,2.9))
    ax.bar(t,d,color='#CFD8DC',width=.82,label='boxes becoming ready'); ax.step(np.r_[t,29]-.5,np.r_[p,p[-1]],where='post',color=C['a'],lw=1.8,label='best plan found'); ax.step(np.r_[t,29]-.5,np.r_[n,n[-1]],where='post',color=C['b'],lw=1.2,ls='--',label='neediest-first linear program')
    ax.set_xlabel('Day (day 1 is a Monday)'); ax.set_ylabel('Boxes or slots'); ax.set_xticks([1,8,15,22,28]); ax.set_xlim(.3,28.7); ax.legend(frameon=False,fontsize=9.0,ncol=3,loc='upper left',bbox_to_anchor=(0,1.15)); save(f,4)
if __name__=='__main__': fig1();fig2();fig3();fig4()
