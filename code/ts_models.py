"""Series de tiempo: red completa y 12 líneas. Origen móvil mensual, horizonte de 90 días."""
import sys,json,warnings,logging,numpy as np,pandas as pd; warnings.filterwarnings('ignore'); logging.getLogger('cmdstanpy').disabled=True
from joblib import Parallel,delayed
from common import *
import holidays
from prophet import Prophet; from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX; from statsmodels.tsa.holtwinters import ExponentialSmoothing
OFF={pd.Timestamp(k):'off_'+str(k)[5:7]+v for k,v in holidays.country_holidays('MX',years=range(2022,2028)).items()}; EXT=ext_holidays(); TAG={**OFF,**EXT.drop_duplicates('ds').set_index('ds').holiday.to_dict()}
a=load(); S={'red':a.groupby('fecha').afluencia.sum()}
for l,g in a.groupby('linea'): S[l.replace('linea ','').upper()]=g.groupby('fecha').afluencia.sum()
S={k:v.asfreq('D') for k,v in S.items()}; H=90; END=S['red'].index.max()
ORI=[o for o in pd.date_range('2024-12-31','2026-06-30',freq='ME')]
def clean(y):
    y=y.astype(float).copy(); m=y.rolling(29,center=True,min_periods=8).median(); y[(y<.05*m)|(y<=0)]=np.nan
    f=y.first_valid_index(); y=y[f:]; ly=np.log(y)
    for k in (7,14,21): ly=ly.fillna(ly.shift(k))
    return ly.ffill()
def X(ds,t0,tags):
    t=(ds-t0).days.values/365.25
    M=[np.ones(len(ds)),t]+[(ds.dayofweek==d).astype(float) for d in range(1,7)]+[f(2*np.pi*k*t) for k in range(1,5) for f in (np.sin,np.cos)]
    tg=pd.Series(ds).map(TAG).values; M+=[(tg==g).astype(float) for g in tags]; return np.column_stack(M)
def fit_all(k,O,h=H):
    y=clean(S[k][:O]); f=pd.date_range(O+pd.Timedelta(days=1),periods=h); r={}
    r['Ingenuo semanal']=np.tile(y.values[-7:],h//7+1)[:h]
    r['Holt-Winters']=ExponentialSmoothing(y.values,trend='add',damped_trend=True,seasonal='add',seasonal_periods=7,initialization_method='estimated').fit().forecast(h)
    r['SARIMA']=SARIMAX(y.values,order=(2,0,1),seasonal_order=(0,1,1,7),enforce_stationarity=False,enforce_invertibility=False).fit(disp=0,maxiter=60).forecast(h)
    # regresión armónica con calendario y errores ARMA; tendencia sobre los últimos dos años
    yy=y.iloc[-1096:]; tg=pd.Series(yy.index).map(TAG).dropna().unique().tolist(); A=X(yy.index,yy.index[0],tg); lam=np.diag([0,0]+[0]*6+[1.]*8+[.3]*len(tg)); b=np.linalg.solve(A.T@A+lam,A.T@yy.values); e=yy.values-A@b
    r['Armónica + ARMA']=X(f,yy.index[0],tg)@b+SARIMAX(e,order=(2,0,1),seasonal_order=(1,0,0,7),enforce_stationarity=False,enforce_invertibility=False).fit(disp=0,maxiter=60).forecast(h)
    for n,hd in (('Prophet, feriados',None),('Prophet, fechas culturales',EXT)):
        np.random.seed(1); m=Prophet(yearly_seasonality=True,weekly_seasonality=True,changepoint_prior_scale=.05,holidays=hd,uncertainty_samples=0); m.add_country_holidays('MX'); m.fit(pd.DataFrame({'ds':y.index,'y':y.values})); r[n]=m.predict(pd.DataFrame({'ds':f})).yhat.values
    return k,O,f,{a:np.exp(b) for a,b in r.items()}
# XGBoost global y directo: objetivo = log(y) - nivel reciente del mismo día de la semana
CL={k:clean(v) for k,v in S.items()}
def feat(k,O,h=H):
    y=CL[k][:O]; f=pd.date_range(O+pd.Timedelta(days=1),periods=h); L4=np.array([y.values[-28:][(y.index[-28:].dayofweek==d)].mean() for d in range(7)]); base=L4[f.dayofweek]; tg=pd.Series(f).map(TAG)
    past=y.index.map(TAG); rel=y-y.rolling(29,center=True,min_periods=10).median(); tag=pd.Series(rel.values,index=y.index).groupby(lambda d:TAG.get(d,'_')).mean()
    ly=f-pd.Timedelta(days=364); lag=y.reindex(ly).values-y.rolling(28).mean().reindex([O-pd.Timedelta(days=364)]).values[0] if O-pd.Timedelta(days=392)>=y.index[0] else np.full(h,np.nan)
    return pd.DataFrame(dict(h=np.arange(1,h+1),dow=f.dayofweek,doy=f.dayofyear,cal=tg.notna().astype(int),te=tg.map(tag).fillna(0).values,lag=lag,tr=y.values[-28:].mean()-y.values[-84:-56].mean(),base=base)),f
def xgb_at(O,h=H):
    Xs=[];ys=[]
    for k in S:
        for o in pd.date_range(O-pd.Timedelta(days=h),pd.Timestamp('2023-02-01'),freq='-14D'):
            if o-CL[k].index[0]<pd.Timedelta(days=150): continue
            F,f=feat(k,o,h); t=CL[k].reindex(f).values; Xs.append(F);ys.append(t-F.base.values)
    Xs=pd.concat(Xs);ys=np.concatenate(ys); c=[x for x in Xs if x!='base']; m=XGBRegressor(n_estimators=350,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=10,objective='reg:absoluteerror',n_jobs=2,random_state=1).fit(Xs[c],ys)
    return {k:(lambda F:np.exp(m.predict(F[c])+F.base.values))(feat(k,O,h)[0]) for k in S}
if __name__=='__main__':
    import pickle,time; t=time.time()
    R=Parallel(n_jobs=2)(delayed(fit_all)(k,O) for O in ORI+[END] for k in S); print('modelos',time.time()-t,flush=True)
    XG={O:xgb_at(O) for O in ORI+[END]}; print('xgb',time.time()-t)
    for k,O,f,r in R:
        r['XGBoost']=XG[O][k]; r['Combinación']=np.exp(np.mean([np.log(r[m]) for m in ('Armónica + ARMA','Prophet, fechas culturales','XGBoost')],0))
    pickle.dump(R,open(CACHE/'ts_forecasts.pkl','wb'))
