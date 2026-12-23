"""STL, estacionariedad, ACF/PACF por serie y cambios de nivel (PELT) por estación."""
from ts_models import *
from statsmodels.tsa.seasonal import MSTL; from statsmodels.tsa.stattools import adfuller,kpss,acf,pacf
import ruptures as rpt,pickle
D={}
for k,v in S.items():
    y=clean(v); m=MSTL(y,periods=(7,365),windows=(21,731),stl_kwargs=dict(robust=True)).fit(); t,s7,s365,e=m.trend,m.seasonal['seasonal_7'],m.seasonal['seasonal_365'],m.resid
    F=lambda c:max(0,1-e.var()/(e+c).var()); d7=y.diff(7).dropna(); q=dict(f7=F(s7),fy=F(s365),ft=F(t),adf=adfuller(y,autolag='AIC')[1],kpss=kpss(y,nlags='auto')[1],adf7=adfuller(d7,autolag='AIC')[1],kpss7=kpss(d7,nlags='auto')[1])
    D[k]=dict(q={a:round(float(b),4) for a,b in q.items()},ac=acf(y,nlags=42)[1:].round(3).tolist(),pa=pacf(d7,nlags=28)[1:].round(3).tolist(),ac7=acf(d7,nlags=28)[1:].round(3).tolist(),n=len(y),i0=(y.index[0]-pd.Timestamp('2022-01-01')).days,t=np.exp(t).round().astype(int).tolist(),s=(100*(np.exp(s7.iloc[-7*52:]).groupby(y.index[-7*52:].dayofweek).mean()-1)).round(1).tolist(),yr=(100*(np.exp(s365.iloc[-365:].groupby(y.index[-365:].month).mean())-1)).round(1).tolist())
    print(k,D[k]['q'],D[k]['s'],D[k]['yr'])
# cambios de nivel por estación: residuo semanal en log, sin estacionalidad anual de la red
M=pd.read_pickle(CACHE/'mad.pkl'); M['y']=np.where(M.closed.astype(bool),np.nan,M.afluencia); p=M.pivot_table(index='fecha',columns=KEY,values='y',aggfunc='sum',min_count=1)
wk=p.resample('W-SUN').median(); net=np.log(S['red'].resample('W-SUN').median()); lw=np.log(wk).sub(net,axis=0)
C={}
for c in lw:
    z=lw[c].dropna(); z=z[z>-20]
    if len(z)<30: C[c]=[]; continue
    x=z.values.reshape(-1,1); sg=np.median(np.abs(np.diff(z.values)))/.6745/np.sqrt(2); b=rpt.Pelt(model='l2',min_size=10,jump=1).fit(x).predict(pen=max(sg,.02)**2*np.log(len(x))*30); r=[]
    for i,(u,w) in enumerate(zip(b[:-1],b[1:])):
        v=0 if i==0 else b[i-1]; d=np.median(z.values[u:w])-np.median(z.values[v:u])
        if abs(np.exp(d)-1)>=.25: r.append([str(z.index[u].date()),round(100*(np.exp(d)-1))])
    C[c]=r
n=np.array([len(v) for v in C.values()]); print('con cambios',(n>0).sum(),'total',n.sum()); al=[(k,*r) for k,v in C.items() for r in v]; al=pd.DataFrame(al,columns=['k','f','d']); al['m']=al.f.str[:7]; print(al.m.value_counts().head(8)); print(al.sort_values('f').tail(25).to_string())
for q in (('linea 9','chabacano'),('linea 8','chabacano'),('linea 9','ciudad deportiva'),('linea 4','consulado')): print(q,C[q])
pickle.dump((D,C),open(CACHE/'ts_desc.pkl','wb'))
