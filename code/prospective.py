"""Prospective check (Table 3): alert vs non-alert station-days in the same months, frozen and refreshed detectors."""
from evaluation import *
d=pd.read_csv(DATA/'frozen_forecast_2026-08_09.csv.gz',parse_dates=['fecha']).merge(M[['fecha']+KEY+['afluencia','closed','mad_flag']],on=['fecha']+KEY)
d['crit']=((d.afluencia<d.yhat_lower)|(d.afluencia>d.yhat_upper))&d.mad_flag&~d.closed
d=d.merge(frame(END,'A')[['fecha']+KEY+['crit']].rename(columns={'crit':'crit_ref'}),on=['fecha']+KEY)
a=pd.read_csv(DATA/'alerts_2026-08_2027-01.csv',parse_dates=['fecha'])[['fecha']+KEY].drop_duplicates(); a['al']=True
x=d.merge(a,on=['fecha']+KEY,how='left'); x['al']=x.al.eq(True); rng=np.random.default_rng(1)
key=pd.to_datetime(['2026-09-15','2026-09-16'])
for sub,q in (('All days',x),('Without 15-16 September',x[~x.fecha.isin(key)])):
    q=q[~q.closed]
    for y,n in (('crit','frozen July forecast'),('crit_ref','refreshed detector')):
        g=q.groupby(['fecha','al'])[y].agg(['sum','size']).unstack(fill_value=0).values.astype(float); r1,r0=q[q.al][y].mean(),q[~q.al][y].mean(); B=[]
        for _ in range(2000):
            z=g[rng.integers(0,len(g),len(g))].sum(0); B.append((z[1]/max(z[3],1))/(z[0]/z[2]))
        print(f'{sub} | {n} | {int(q[q.al][y].sum())}/{q.al.sum()} | {100*r1:.1f}% vs {100*r0:.1f}% | ratio {r1/r0:.1f}',np.round(np.percentile(B,[2.5,97.5]),1))
q=x[~x.closed&~x.fecha.isin(key)]; q=q.assign(r=q.afluencia/q.yhat-1)
print('Median deviation from the frozen forecast: alert',round(q[q.al].r.median(),3),'| other',round(q[~q.al].r.median(),3))
print(q[q.al].groupby(KEY).agg(n=('r','size'),median_dev=('r','median')).sort_values('n',ascending=False).head(8).round(3))
