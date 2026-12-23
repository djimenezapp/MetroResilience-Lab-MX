from evaluation import *
D=pd.read_parquet(CACHE/'D.parquet'); V=D[~D.closed].copy(); V['T']=V.tag.isin(['easter-1','easter-2','easter-3'])
print('Triduum share crit A',V[V['T']].crit.sum()/V.crit.sum(),'n',V[V['T']].crit.sum(),'rate',V[V['T']].crit.mean(),'B',V[V['T']].crit_B.sum(),V[V['T']].crit_B.mean())
g=V.groupby(np.select([V['T'],V.tag.str.startswith('easter'),V.offi,V.cal],['triduum','other easter fortnight','official','cultural'],'ordinary'))
t=g.agg(days=('fecha','nunique'),n=('crit','size'),A=('crit','sum'),rA=('crit','mean'),B=('crit_B','sum'),rB=('crit_B','mean'))
c=V[V.crit==1]; t['pax']=c.dev.abs().groupby(g.grouper.result_index.take(g.ngroup()[c.index]) if False else np.select([c['T'],c.tag.str.startswith('easter'),c.offi,c.cal],['triduum','other easter fortnight','official','cultural'],'ordinary')).sum(); t['paxsh']=t.pax/t.pax.sum(); print(t.round(4).to_string(),'\npax total',t.pax.sum(), 'A→B on cal days',V[V.cal].crit.sum(),V[V.cal].crit_B.sum(),'ord',V[~V.cal].crit.sum(),V[~V.cal].crit_B.sum())
# week-block bootstrap for calendar share
w=((V.fecha-V.fecha.min()).dt.days//7); q=V.assign(w=w).groupby('w').apply(lambda z:pd.Series([z.crit.sum(),z[z.cal].crit.sum(),z.crit_B.sum(),z[z.cal].crit_B.sum()])).values; rng=np.random.default_rng(0)
b=np.array([q[rng.integers(0,len(q),len(q))].sum(0) for _ in range(2000)]); print('share CI A',np.percentile(b[:,1]/b[:,0],[2.5,97.5]),'B',np.percentile(b[:,3]/b[:,2],[2.5,97.5]))
# detector sensitivity
a0=load(); base=V.set_index(['fecha']+KEY); 
for win,z in ((5,3.5),(5,3.0),(5,5.0),(8,3.5),(8,5.0)):
    m=mad_detector(a0,win,z).set_index(['fecha']+KEY).mad_flag.reindex(base.index).fillna(False); A=(base.pf.astype(bool)&m); B=(base.pf_B.astype(bool)&m)
    print('win',win,'z',z,'A%',round(A.mean()*100,2),'calshare A',round(A[base.cal].sum()/A.sum(),3),'B%',round(B.mean()*100,2),'calshare B',round(B[base.cal].sum()/B.sum(),3),'jacc A',round((A&(base.crit==1)).sum()/(A|(base.crit==1)).sum(),3))
r=(V.afluencia/V['med']-1).abs()>.30; r&=V['med'].notna(); print('model-free 30%: rate',r.mean(),'cal share',V[r].cal.mean())
r=(V.pf); print('Prophet band only A',V[V.pf].cal.mean(),V.pf.mean())
# OSINT
b=pd.read_csv(DATA/'investigated_anomalies.csv'); b['fecha']=pd.to_datetime(b.Fecha); b['linea']=b.Linea; b['estacion']=b.Estacion.replace({'gómez farias':'gómez farías'})
h=b.Hallazgo_Principal; b['grp']=np.select([h.str.startswith('Falsa'),h.str.startswith('Falla Oculta')],['none','unreported'],'documented'); b['cal']=b.fecha.isin(list(TAG))
b=b.merge(D[['fecha']+KEY+['crit','crit_B','closed']],on=['fecha']+KEY,how='left'); print(b.grp.value_counts(),b.crit.isna().sum())
from statsmodels.stats.proportion import proportion_confint as ci
for n,k in (('all',b.crit.notna()|True),('crit A now',b.crit==1),('crit B now',b.crit_B==1),('cal',b.cal),('ord',~b.cal)):
    x=b[k]; d=(x.grp=='documented'); print(n,len(x),x.grp.value_counts().to_dict(),round(d.mean(),3),np.round(ci(d.sum(),len(x),method='wilson'),3))
print(pd.crosstab(b.Hallazgo_Principal,b.cal)); print('unsourced attributed',((b.grp=='documented')&~b.has_source).sum())
# stations
co=pd.read_csv(DATA/'station_coordinates.csv'); co['estacion']=co.estacion.replace({'gómez farias':'gómez farías'}); co=co.drop_duplicates(KEY)
s=V.groupby(KEY).apply(lambda z:pd.Series(dict(mean=z.afluencia.mean(),rA=z.crit.mean(),rcal=z[z.cal].crit.mean(),rord=z[~z.cal].crit.mean(),rordB=z[~z.cal].crit_B.mean(),calrel=(z[z.cal].dev.sum()/z[z.cal].yhat.sum()),tri=(z[z['T']].dev.sum()/z[z['T']].yhat.sum()),n=len(z)))).reset_index().merge(co,on=KEY,how='left'); print('sin coord',s.lat.isna().sum()); s.to_csv(RES/'stations.csv',index=False); s=s[s.lat.notna()]
from scipy.spatial import cKDTree
u=s.groupby('estacion').agg(lat=('lat','mean'),lon=('lon','mean'),rcal=('rcal','mean'),rord=('rord','mean'),rordB=('rordB','mean'),tri=('tri','mean')).reset_index(); X=np.c_[u.lat*111,u.lon*104]; idx=cKDTree(X).query(X,6)[1][:,1:]
for v in ('rcal','rord','rordB','tri'):
    z=(u[v]-u[v].mean()).values; I=lambda z:(z*z[idx].mean(1)).sum()/(z@z); o=I(z); p=[I(rng.permutation(z)) for _ in range(9999)]; print('Moran',v,len(u),round(o,3),(1+np.sum(np.array(p)>=o))/10000)
print(s[['mean','rcal','rord','rordB','tri']].corr('spearman').round(2)); print(s.sort_values('tri')[KEY+['tri','rcal','mean']].head(6)); print(s.sort_values('tri')[KEY+['tri','rcal','mean']].tail(6)); print(s.groupby('linea')[['rcal','rord','tri']].mean().round(3)); print(s[['rcal','rord','tri']].describe().round(3))
# conformal
P=pd.read_parquet(CACHE/'preds_lead.parquet'); E=P[(P.proto=='exante')&(P.O!='2026-07-31')&(P.fecha<='2026-08-31')]
for v in 'AB':
    for l in (1,2,3):
        cov=[];raw=[];ww=[];w0=[]
        for O in sorted(E.O.unique()):
            te=E[(E.v==v)&(E.lead==l)&(E.O==O)]; cal=E[(E.v==v)&(E.lead==l)&(E.fecha<=O)&(E.O<O)]
            if len(cal)<5000 or len(te)==0 or O<pd.Timestamp('2025-08-31'): continue
            sc=lambda q:np.maximum(q.yhat_lower-q.afluencia,q.afluencia-q.yhat_upper)/(q.yhat_upper-q.yhat_lower).clip(lower=1)
            k=np.quantile(sc(cal),.95); cov+=list(sc(te)<=k); raw+=list(sc(te)<=0); W=(te.yhat_upper-te.yhat_lower); ww.append((W.sum()*(1+2*k))); w0.append(W.sum())
        print('conf',v,l,len(cov),round(np.mean(raw),3),round(np.mean(cov),3),'width x',round(sum(ww)/sum(w0),2))
