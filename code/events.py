"""External events against ridership -> visor/eventos.json. Rain: Open-Meteo archive (ECMWF IFS, 9 km). Earthquakes: USGS ComCat.
Dated events with press sources: data/events/events.csv"""
from common import *
import json,holidays
EV=DATA/'events'; LN=['1','2','3','4','5','6','7','8','9','A','B','12']; I0=pd.Timestamp('2022-01-01')
s=pd.read_csv(EV/'rain_open-meteo_daily.csv',parse_dates=['fecha']).set_index('fecha').mm
M=pd.read_pickle(CACHE/'mad.pkl'); M['L']=M.linea.str.replace('linea ','').str.upper(); M['closed']=M.closed.astype(bool); O=M[~M.closed&(M.med>0)]
q=O.groupby('fecha'); T=100*(q.afluencia.sum()/q.med.sum()-1); q=O.groupby(['fecha','L']); X=(100*(q.afluencia.sum()/q.med.sum()-1)).unstack()[LN]
off=set(pd.to_datetime(list(holidays.country_holidays('MX',years=range(2022,2028)).keys()))); ext=set(ext_holidays().ds)
cal=np.array([bool(d in off|ext or (d.month==12 and d.day>=20) or (d.month==1 and d.day<=7)) for d in T.index])
U=json.load(open(ROOT/'visor'/'atipicos.json'))['d']; vt=pd.Series(U['v'],index=[I0+pd.Timedelta(days=i) for i in U['i']])
D=pd.DataFrame({'T':T,'r':s,'p':s.shift(1)}).loc[T.index]; D['v']=vt.reindex(D.index); D=D[~cal]; W=D[D.index.month.isin(range(5,11))].dropna(); rng=np.random.default_rng(1)
def grp(D,col,cuts=((-1,.99),(1,4.99),(5,14.99),(15,24.99),(25,99))):
    o=[]
    for a,b in cuts:
        x=D[(D[col]>a)&(D[col]<=b)]; t=x['T'].values; bt=np.median(rng.choice(t,(4000,len(t))),axis=1); o.append([len(x),round(float(np.median(t)),2),*np.percentile(bt,[2.5,97.5]).round(2).tolist(),round(100*float((x.v>=5).mean()),1)])
    return o
R={'mismo':grp(W,'r'),'previo':grp(W,'p')}; XW=X.loc[W.index]
RL=[[l,round(float(XW.loc[W.r>=15,l].median()-XW.loc[W.r<1,l].median()),1),round(float(XW.loc[W.p>=15,l].median()-XW.loc[W.p<1,l].median()),1)] for l in LN]
Q=[('2022-09-19','M7.6, Michoacán',7.6),('2022-09-22','M6.8, Michoacán',6.8),('2022-12-11','M6.0, Guerrero',6.0),('2023-12-07','M5.7, Puebla',5.7),('2025-01-12','M6.2, Michoacán',6.2),('2025-03-14','M5.6, Oaxaca',5.6),('2025-08-02','M5.8, Oaxaca',5.8),('2026-01-02','M6.5, Guerrero',6.5),('2026-02-08','M5.7, Oaxaca',5.7),('2026-05-04','M5.5, Oaxaca',5.5)]
SI=[[(pd.Timestamp(d)-I0).days,n,m,round(float(T[d]),1),int(vt.get(pd.Timestamp(d),0)),int(cal[T.index.get_loc(pd.Timestamp(d))])] for d,n,m in Q]
if __name__=='__main__':
    print('n',len(W)); [print(k,v) for k,v in R.items()]; print(RL); print('SI',SI); print('spearman',W[['r','p','T']].corr('spearman').round(3).values.tolist(), 'sd T',W['T'].std())
    z=lambda l,e:M[(M.linea==l)&(M.estacion==e)].set_index('fecha'); al=z('linea 2','allende'); zo=z('linea 2','zócalo/tenochtitlan'); pc=100*(al.afluencia/al.med-1)
    for a,b in (('2024-05-15','2024-06-07'),('2024-06-08','2024-06-11'),('2024-06-12','2024-06-23'),('2025-05-15','2025-06-08'),('2026-05-25','2026-06-23')): print(a,b,int(zo.closed[a:b].sum()),'allende mediana',round(pc[a:b].median()),'primeras 5 sem',round(pc[a:b][:14].median()),'cerrada',int(al.closed[a:b].sum()),'red',round(T[a:b].median(),1),'max vot',int(vt[a:b].max()))
    mm=M[M.fecha=='2025-05-23']; print(mm[mm.estacion.isin(['terminal aérea','hangares','oceanía','boulevard puerto aéreo'])][['L','estacion','afluencia','med']])
    x=X.copy(); x[cal]=np.nan; sd=x.sub(T,axis=0); print('mayores caidas de linea fuera de calendario'); st=sd.stack().sort_values(); print([(str(i[0].date()),i[1],round(X.loc[i]),int(vt.get(i[0],0))) for i in st.index[:40]])
    ev=pd.read_csv(EV/'events.csv',parse_dates=['inicio','fin']); L=[]
    for r in ev.itertuples():
        d=pd.date_range(r.inicio,r.fin if pd.notna(r.fin) else r.inicio); k,_,a=r.alcance.partition(':')
        if k=='S': l,e=a.split('|'); x=M[(M.linea==l)&(M.estacion==e)&~M.closed].set_index('fecha').reindex(d); y=(100*(x.afluencia/x.med-1)).median()
        else: y=(X[a] if k=='L' else T).reindex(d).median()
        L.append([r.tipo,(r.inicio-I0).days,len(d),r.evento,k,a.split('|')[0].replace('linea ','') if a else '',round(float(y)),int(vt.reindex(d).max()),r.fuente,r.url])
    for z_ in L: print(z_[:8])
    json.dump(dict(rain=R,rl=RL,si=SI,ev=L,base=[round(float(D['T'].quantile(.05)),1),round(float(D['T'].quantile(.95)),1)]),open(ROOT/'visor'/'eventos.json','w'),ensure_ascii=False,separators=(',',':')); print(np.percentile(D['T'],[5,95]))
