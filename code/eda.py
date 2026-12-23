"""Exploratory data analysis: quality, distribution, calendar, concentration and links between lines -> visor/eda.json"""
from common import *
import json,holidays
raw=pd.read_csv(DATA/'ridership_2022-01_2026-09.csv.gz',parse_dates=['fecha']); M=pd.read_pickle(CACHE/'mad.pkl')
M['L']=M.linea.str.replace('linea ','').str.upper(); M['closed']=M.closed.astype(bool); days=pd.date_range(M.fecha.min(),M.fecha.max()); N=len(days)
off=set(pd.to_datetime(list(holidays.country_holidays('MX',years=range(2022,2027)).keys()))); ext=set(ext_holidays().ds); hol=off|ext
J={'n':N}
full=len(raw); nser=raw.groupby(['linea','estacion']).ngroups
J['q']=dict(raw=full,cols=list(raw.columns),ser=nser,ser2=M.groupby(KEY).ngroups,nul=int(raw.afluencia.isna().sum()),dup=int(raw.duplicated(['fecha','linea','estacion']).sum()),neg=int((raw.afluencia<0).sum()),zero=int((M.afluencia==0).sum()),closed=int(M.closed.sum()),low=int((M.closed&(M.afluencia>0)).sum()),rows=len(M),exp=M.groupby(KEY).ngroups*N,open=int((~M.closed).sum()))
g=M.groupby('L').agg(st=('estacion','nunique'),cl=('closed','mean')); 
mon=M.assign(m=M.fecha.dt.year*12+M.fecha.dt.month-1-2022*12).groupby(['L','m']).closed.mean().unstack()
J['miss']={l:(100*mon.loc[l]).round(1).tolist() for l in mon.index}
O=M[~M.closed]
def dist(d):
    v=d.afluencia.values; e=np.linspace(2,5.4,35); c=np.histogram(np.log10(np.clip(v,100,None)),e)[0]; d2=[]
    for k in range(7): x=d.afluencia[d.dow==k].values; d2.append([int(q) for q in np.percentile(x,[5,25,50,75,95])])
    lv=np.log(v); sk=lambda z:float(((z-z.mean())**3).mean()/z.std()**3)
    return dict(h=c.tolist(),box=d2,p=[int(q) for q in np.percentile(v,[5,25,50,75,95])],mean=int(v.mean()),sd=int(v.std()),max=int(v.max()),sk=[round(sk(v),2),round(sk(lv),2)],n=len(v))
def heat(d):
    s=d.groupby('fecha').afluencia.sum().reindex(days); y=pd.DataFrame({'v':s}); y['m']=y.index.month-1; y['d']=y.index.dayofweek; y=y[~y.index.isin(hol)]
    z=y.pivot_table(index='d',columns='m',values='v',aggfunc='median'); c=pd.DataFrame({'v':s}); c['r']=c.v/c.v.rolling(29,center=True,min_periods=10).median()
    yr=s.groupby(s.index.year).mean(); m9=s[s.index.month<=9].groupby(lambda q:q.year).mean()
    return dict(m=[[None if np.isnan(q) else int(q) for q in r] for r in z.values],yr={int(a):int(b) for a,b in m9.items()})
S={'red':O}; S.update({l:O[O.L==l] for l in O.L.unique()})
J['d']={k:dist(v) for k,v in S.items()}; J['c']={k:heat(M if k=='red' else M[M.L==k]) for k in S}
tot=M.groupby(['L','estacion']).afluencia.sum().sort_values(ascending=False); sh=(tot.cumsum()/tot.sum()); J['pareto']=(100*sh).round(2).tolist(); J['top']=[[l,e,round(100*v/tot.sum(),2)] for (l,e),v in tot.head(10).items()]
x=np.sort(tot.values); n=len(x); J['gini']=round(float(2*(np.arange(1,n+1)*x).sum()/(n*x.sum())-(n+1)/n),3); J['n50']=int((sh<.5).sum()+1); J['n80']=int((sh<.8).sum()+1)
W=M.groupby(['fecha','L']).afluencia.sum().unstack(); W=W.where(W>0); order=['1','2','3','4','5','6','7','8','9','A','B','12']; W=W[order]
lw=np.log(W); r=lw-lw.shift(7); ok=~(r.index.isin(hol)|r.index.isin([h+pd.Timedelta(days=7) for h in hol])); J['cr']={'o':order,'raw':lw.corr('spearman').round(2).values.tolist(),'dif':r[ok].corr('spearman').round(2).values.tolist()}
t=M[M.fecha.isin(hol)]; J['hol']=[len([d for d in days if d in hol]),round(100*M[M.fecha.isin(ext-off)].groupby('fecha').afluencia.sum().median()/M.groupby('fecha').afluencia.sum().median()-100,1)]
json.dump(J,open(ROOT/'visor'/'eda.json','w'),ensure_ascii=False,separators=(',',':'))
if __name__=='__main__':
    print(J['q']); print(J['gini'],J['n50'],J['n80'],J['top'],J['hol'])
    for k in ('red','1','12','4'): print(k,J['d'][k],J['c'][k]['yr'])
    for a in ('raw','dif'): print(pd.DataFrame(J['cr'][a],order,order).to_string())
    print({l:np.mean(v).round(1) for l,v in J['miss'].items()}); print(J['c']['red']['m'])
    top=O.sort_values('afluencia',ascending=False).head(6)[['fecha','L','estacion','afluencia']]; print(top.to_string())
    exp=O.groupby(KEY).size(); print(M.groupby(KEY).size().describe()[['min','max']])
