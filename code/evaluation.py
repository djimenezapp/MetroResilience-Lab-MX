"""Ex-ante evaluation of calendar-based risk models against retrospective anomaly labels."""
import pandas as pd,numpy as np,holidays,json,warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from common import *
M=pd.read_pickle(CACHE/'mad.pkl'); END=M.fecha.max()
hol=holidays.country_holidays('MX',years=range(2022,2028)); OFF={pd.Timestamp(k):v for k,v in hol.items()}
EXT=ext_holidays().drop_duplicates('ds').set_index('ds').holiday.to_dict()
TAG={**{k:'off:'+v for k,v in OFF.items()},**EXT}
off=pd.DatetimeIndex(sorted(OFF)); pas=pd.DatetimeIndex([pd.Timestamp(easter(y)) for y in range(2022,2028)])
def cal(f):
    f=pd.DatetimeIndex(f); i=off.searchsorted(f); nx=off[np.minimum(i,len(off)-1)]; pv=off[np.maximum(i-1,0)]; c=pas[pas.get_indexer(f,method='nearest')]
    return pd.DataFrame(dict(fecha=f,mes=f.month,dia_mes=f.day,semana=f.isocalendar().week.values.astype(int),fest=f.isin(off).astype(int),
     cult=[int((m,d) in CULT) for m,d in zip(f.month,f.day)],a_fest=np.clip((nx-f).days,0,30),desde=np.clip((f-pv).days,0,30),pascua=np.clip((f-c).days,-30,30),
     lluvia=f.month.isin([6,7,8,9,10]).astype(int),calor=f.month.isin([3,4,5]).astype(int),cont=f.month.isin([2,3,4,5,6]).astype(int)))
CAL=[c for c in cal(['2025-01-01']).columns if c!='fecha']; DAYS=cal(pd.date_range('2022-01-01','2027-03-01'))
PRO=['yhat_rel','banda_rel','hol_rel','year_rel']; STA=['lin','r_crit','r_up','logd','pctd','cvd']
def frame(O,v):
    f=pd.read_parquet(CACHE/f'fits/{O:%Y%m%d}_{v}.parquet')
    d=f.merge(M[['fecha']+KEY+['afluencia','closed','mad_flag','z','med']],on=['fecha']+KEY,how='left')
    d['pf']=(d.afluencia<d.yhat_lower)|(d.afluencia>d.yhat_upper); d['crit']=(d.pf&d.mad_flag&~d.closed).astype(int)
    d['dow']=d.fecha.dt.dayofweek; return d
def feats(d,tr):
    tr=tr.assign(b=(tr.yhat_upper-tr.yhat_lower)/tr.yhat.clip(lower=1),up=((tr.crit==1)&(tr.afluencia>tr.yhat)).astype(int))
    n=tr.groupby(KEY+['dow']).agg(nd=('yhat','mean'),bd=('b','mean')).clip(lower=1e-3).reset_index()
    s=tr.groupby(KEY).agg(ns=('yhat','mean'),r_crit=('crit','mean'),r_up=('up','mean'),mu=('afluencia','mean'),sd=('afluencia','std')).reset_index()
    s['logd']=np.log10(s.mu.clip(lower=1)); s['pctd']=s.mu.rank(pct=True); s['cvd']=s.sd/s.mu
    x=d.merge(DAYS,on='fecha',how='left').merge(n,on=KEY+['dow'],how='left').merge(s,on=KEY,how='left')
    y=x.yhat.clip(lower=1); x['yhat_rel']=y/x.nd; x['banda_rel']=(x.yhat_upper-x.yhat_lower)/y/x.bd; x['hol_rel']=x.holidays/x.ns.clip(lower=1); x['year_rel']=x.yearly/x.ns.clip(lower=1)
    x['lin']=x.linea.map({l:i for i,l in enumerate(sorted(M.linea.unique()))}); return x
def xgb(): return XGBClassifier(n_estimators=300,max_depth=6,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=20,eval_metric='aucpr',n_jobs=2,random_state=42,tree_method='hist')
def fitpred(tr,te):
    r=tr.groupby('dow').crit.mean(); w=np.where(tr.crit==1,tr.crit.mean()/tr.dow.map(r),1.)
    out={}
    out['station']=te.r_crit.fillna(tr.crit.mean()).values
    t=tr.fecha.map(TAG).fillna('ordinary'); k=tr.groupby(t).crit.mean(); out['lookup']=te.fecha.map(TAG).fillna('ordinary').map(k).fillna(k['ordinary']).values
    m=RandomForestClassifier(300,max_samples=.25,min_samples_leaf=100,n_jobs=2,random_state=42).fit(tr[CAL+PRO+STA].fillna(0),tr.crit,w); out['rf']=m.predict_proba(te[CAL+PRO+STA].fillna(0))[:,1]
    out['xgb_cal']=xgb().fit(tr[CAL+STA],tr.crit,sample_weight=w).predict_proba(te[CAL+STA])[:,1]
    out['xgb']=xgb().fit(tr[CAL+PRO+STA],tr.crit,sample_weight=w).predict_proba(te[CAL+PRO+STA])[:,1]
    return pd.DataFrame(out,index=te.index)
