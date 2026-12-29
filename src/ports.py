"""Instance generator calibrated to published figures. Everything marked DATA has a public source (see SOURCES); everything marked ASSUMED does not."""
import numpy as np
from slots import Instance
SOURCES={
 'BITRE':'BITRE Waterline 70 (2024), June quarter 2023: Tables 1.2, 1.3 (volumes, visits, truck and rail split, 40-foot share), 1.10 (visits by ship size), 3.2, 3.3 (truck slots offered and used by weekday)',
 'TraPac':'TraPac Los Angeles schedule Rev. 14, effective 23 Nov 2026: priority appointment $104; TTI Long Beach 2026 tariff: $100',
 'PierPass':'Traffic Mitigation Fee from 1 Aug 2026: $40.63 per TEU, $81.26 for other sizes (as listed by Dray Insight)',
 'HummelsSchaur':'Hummels and Schaur (2013), American Economic Review 103(7): a day in transit is worth 0.6 to 2.1 percent of cargo value',
 'PortLA':'Port of Los Angeles, calendar 2025: $301 billion of cargo, 10.2 million TEU including empties',
 'Houston':'Port Houston container gate closures found in public notices and news, 2021-2026 (closures.csv)'}
# DATA: three terminals share the port's traffic in both cities, so figures are per average terminal
PORTS=dict(
 Sydney=dict(terminals=3,full_import_teu=318.7e3,forty=.616,by_truck=197.4/256.1,visits=291,ship_mix=[55,139,172,149,69],used=dict(week=161.4,sat=12.2,sun=11.3),offered=dict(week=270.3,sat=23.0,sun=20.4)),
 Melbourne=dict(terminals=3,full_import_teu=342.5e3,forty=.616,by_truck=287.8/312.5,visits=272,ship_mix=[21,140,161,124,71],used=dict(week=241.5,sat=18.4,sun=18.4),offered=dict(week=316.5,sat=26.9,sun=41.8)))
SHIP_TEU=np.array([1000,2250,4100,6350,8750.])      # DATA: midpoints of the Table 1.10 size classes
VALUE=301e9/10.2e6*1.616                            # DATA: at least this much cargo value per box of 1.616 TEU
WAIT=np.round([.006*VALUE,np.sqrt(.006*.25/365)*VALUE,.25/365*VALUE])  # DATA for the first (0.6% of value a day) and last (25% a year, the usual carrying charge, ASSUMED); middle = geometric mean
SHARE=np.array([.2,.3,.5])                          # ASSUMED: share of boxes by urgency
SLOT=round(.384*40.63+.616*81.26)                   # DATA proxy: average fee per box that funds the Los Angeles-Long Beach gate programme
PREMIUM=104.                                        # DATA: a gate move without an appointment
YARD=10.                                            # ASSUMED: terminal cost of holding a ready box one more day
LAG=np.array([.05,.20,.25,.20,.13,.10,.07])         # ASSUMED shape: days from discharge until the owner is ready; mean set so that pickup comes about 3.5 days after discharge
CLOSURES=dict(recorded=(7/1490,1-7/16),strained=(.02,1-7/16),severe=(.10,1-7/16))  # DATA for 'recorded' (7 closures, 16 days, about 1,490 open weekdays); same length, more often, for the other two (ASSUMED)
def volume(port):
    """boxes picked up by truck per average terminal and week, and ship visits per week"""
    P=PORTS[port]; return P['full_import_teu']/(1+P['forty'])*P['by_truck']/P['terminals']/13,P['visits']/P['terminals']/13
def generate(port,closures,seed,T=28,premium_share=.10,**kw):
    """One terminal, T days from a Monday: weekly services on random weekdays, ship size from the observed mix, call size proportional to ship size with 25% noise."""
    r=np.random.default_rng([seed,sorted(PORTS).index(port)]); P=PORTS[port]; vol,vis=volume(port); n=int(vis)+(r.random()<vis%1); mix=np.array(P['ship_mix'],float); wd=r.integers(0,7,n); cap=r.choice(SHIP_TEU,n,p=mix/mix.sum())
    used=P['used']; tot=sum(used.values()); keep={5:min(1,7*used['sat']/tot),6:min(1,7*used['sun']/tot)}; ready=np.zeros(T+14)
    for week in range(-2,T//7+1):
        for s in range(n):
            day=7*week+wd[s]; size=cap[s]*np.exp(r.normal(0,.25)-.25**2/2)
            for lag,f in enumerate(LAG):
                t=day+lag; b=size*f; k=keep.get(t%7,1.)
                for tt,bb in ((t,b*k),(t+7-t%7,b*(1-k))):
                    if 0<=tt<T: ready[tt]+=bb
    ready=ready[:T]*(vol*T/7)/ready[:T].sum(); q,s=CLOSURES[closures] if isinstance(closures,str) else closures
    a=dict(w=WAIT,lam=YARD,g=PREMIUM,c=float(SLOT),share=SHARE); a.update(kw); sh=a.pop('share'); nu=a.pop('nu',0.); return Instance(ready[:,None]*np.asarray(sh),a['w'],a['lam'],a['g'],premium_share*vol/7,a['c'],q,s,nu=nu)
if __name__=="__main__":
    print('value per box $%.0f, waiting cost per day %s, slot cost $%d, premium $%d'%(VALUE,WAIT,SLOT,PREMIUM))
    for p in PORTS:
        v,n=volume(p); u,o=PORTS[p]['used'],PORTS[p]['offered']; print('%s: %.0f boxes and %.1f visits a week per terminal; %.0f boxes a visit; slots offered per slot used %.2f; weekend share of use %.1f%%'%(p,v,n,v/n,sum(o.values())/sum(u.values()),100*(u['sat']+u['sun'])/sum(u.values())))
    I=generate('Sydney','recorded',1); print('ready boxes by day',np.round(I.d.sum(1)).astype(int)); print('closure chance %.4f, stays closed %.4f, closed share %.3f'%(I.q,I.s,I.q/(I.q+1-I.s)))
