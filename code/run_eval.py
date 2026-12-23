from evaluation import *
import os
res=[]
for v in 'AB':
    ref=frame(END,v); ref.to_parquet(CACHE/f'ref_{v}.parquet')
    lab=ref[['fecha']+KEY+['crit','pf']].rename(columns={'crit':'y','pf':'pf_ref'}); lab['dev_ref']=ref.afluencia-ref.yhat
    # P1: the report's protocol: in-sample Prophet features, single split
    d=ref[~ref.closed]; C=pd.Timestamp('2025-09-01'); tr=d[d.fecha<C]
    # station statistics from training part, weekday levels from the whole series (as in the original code)
    X=feats(d,tr); a,b=X[X.fecha<C],X[X.fecha>=C]; p=fitpred(a,b); o=pd.concat([b[['fecha','dow']+KEY+['afluencia','yhat','yhat_lower','yhat_upper']],p],axis=1); o['y']=b.crit; o['proto']='insample'; o['v']=v; o['O']=C; res.append(o)
    for O in sorted({pd.Timestamp(f[:8]) for f in os.listdir(CACHE/'fits') if f.endswith(v+'.parquet')}-{END}):
        d=frame(O,v); d=d[~d.closed.fillna(True).astype(bool)]; tr=d[d.fecha<=O]; X=feats(d,tr); a,b=X[X.fecha<=O],X[X.fecha>O]
        p=fitpred(a,b); o=pd.concat([b[['fecha','dow']+KEY+['afluencia','yhat','yhat_lower','yhat_upper']],p],axis=1)
        o['y_frozen']=b.crit; o=o.merge(lab,on=['fecha']+KEY); o['proto']='exante'; o['v']=v; o['O']=O; res.append(o); print(v,O.date(),len(o),flush=True)
pd.concat(res,ignore_index=True).to_parquet(CACHE/'preds.parquet')
