"""Prophet fits for every series x origin x calendar variant (A official holidays, B extended calendar)."""
import sys,logging,os,numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore'); logging.getLogger('cmdstanpy').disabled=True; logging.getLogger('prophet').setLevel(50)
from prophet import Prophet
from joblib import Parallel,delayed
from common import *
a=mad_detector(load()); a.to_pickle(CACHE/'mad.pkl'); END=a.fecha.max()
H=ext_holidays()
def one(k,g,O,var):
    tr=g[(g.fecha<=O)&~g.closed]
    if len(tr)<200 or (g[(g.fecha<=O)&(g.fecha>O-pd.Timedelta(days=60))].closed.all()): return None
    np.random.seed(42)
    m=Prophet(yearly_seasonality=True,weekly_seasonality=True,changepoint_prior_scale=.03,interval_width=.95,holidays=H if var=='B' else None)
    m.add_country_holidays('MX'); m.fit(tr.rename(columns={'fecha':'ds','afluencia':'y'})[['ds','y']])
    ds=pd.date_range(g.fecha.min(),min(O+pd.Timedelta(days=184),END) if O<END else END)
    f=m.predict(pd.DataFrame({'ds':ds}))[['ds','yhat','yhat_lower','yhat_upper','holidays','yearly']]
    for c in ['yhat','yhat_lower','yhat_upper']: f[c]=f[c].clip(lower=0)
    f['linea'],f['estacion']=k; return f.astype({c:'float32' for c in ['yhat','yhat_lower','yhat_upper','holidays','yearly']})
gs=list(a.groupby(KEY))
orig=[END,pd.Timestamp('2026-07-31')]+[o for o in pd.date_range('2024-12-31','2026-06-30',freq='2ME')]
for O in orig:
    for v in 'AB':
        fn=CACHE/f'fits/{O:%Y%m%d}_{v}.parquet'
        if os.path.exists(fn): continue
        r=Parallel(n_jobs=2)(delayed(one)(k,g,O,v) for k,g in gs)
        ok=[x for x in r if x is not None]; pd.concat(ok).rename(columns={'ds':'fecha'}).to_parquet(fn); print(fn,len(ok),flush=True)
