"""Error por modelo, horizonte y tipo de día; Diebold-Mariano; intervalos conformes; pronóstico oct-dic 2026."""
from ts_models import *
import pickle; R=pickle.load(open(CACHE/'ts_forecasts.pkl','rb')); D,C=pickle.load(open(CACHE/'ts_desc.pkl','rb'))
MO=['Ingenuo semanal','Holt-Winters','SARIMA','Armónica + ARMA','Prophet, feriados','Prophet, fechas culturales','XGBoost','Combinación']
rows=[]
for k,O,f,r in R:
    if O==END: continue
    y=S[k].reindex(f).astype(float); lv=S[k][:O].iloc[-60:].median(); ok=(y>.05*lv).values
    for m in MO: rows.append(pd.DataFrame(dict(k=k,O=O,f=f,h=np.arange(1,H+1),y=y.values,p=r[m],m=m))[ok])
P=pd.concat(rows); P['c']=P.f.isin(TAG); P['e']=(P.y-P.p).abs(); P.to_parquet(CACHE/'ts_predictions.parquet')
W=lambda g:100*g.e.sum()/g.y.sum(); hb=[(1,7),(8,30),(31,90)]
out={}
for k in S:
    g=P[P.k==k]; T={}
    for m in MO:
        q=g[g.m==m]; T[m]=[round(W(q),2)]+[round(W(q[q.h.between(*b)]),2) for b in hb]+[round(W(q[~q.c]),2),round(W(q[q.c]),2)]
    out[k]=T
print(pd.DataFrame(out['red'],index=['total','1-7','8-30','31-90','ord','cal']).T.to_string()); print(pd.DataFrame({k:{m:v[0] for m,v in t.items()} for k,t in out.items()}).to_string())
# prueba de Diebold-Mariano por origen (bloques): diferencia de WAPE por origen, varianza de Newey-West con 2 rezagos
def dm(k,a,b):
    g=P[P.k==k]; w=lambda m:g[g.m==m].groupby('O').apply(W); d=(w(a)-w(b)).values; n=len(d); u=d-d.mean(); v=u@u/n+2*sum((1-j/3)*(u[j:]@u[:-j])/n for j in (1,2)); from scipy.stats import t; s=d.mean()/np.sqrt(v/n); return round(d.mean(),2),round(2*t.sf(abs(s),n-1),4),int((d>0).sum()),n
for k in S:
    T=out[k]; best=min(T,key=lambda m:T[m][0]); print(k,best,{m:dm(k,m,'Combinación') for m in ('Ingenuo semanal','SARIMA','Prophet, feriados','XGBoost')})
print('cultural vs feriados red',dm('red','Prophet, feriados','Prophet, fechas culturales'))
# conforme secuencial: cuantil 90% del error log de orígenes cuyos 90 días ya terminaron
P['r']=np.log(P.y/P.p).abs(); B=P[P.m=='Combinación']; cov=[]; blk=lambda h:np.digitize(h,[8,31])
B=B.assign(b=blk(B.h))
for k in S:
    g=B[B.k==k]
    for O in ORI:
        past=g[g.f<=O]; past=past[past.O<=O-pd.Timedelta(days=90)]
        if past.O.nunique()<4: continue
        q=past.groupby('b').r.quantile(.9); t=g[g.O==O]; cov.append(pd.DataFrame(dict(k=k,c=t.c,i=t.r.values<=t.b.map(q).values)))
cov=pd.concat(cov); print('cobertura',cov.i.mean(),cov.groupby('c').i.mean().to_dict(),cov.groupby('k').i.mean().round(3).to_dict())
Q={k:B[B.k==k].groupby('b').r.quantile(.9).tolist() for k in S}
J={'m':MO,'s':{},'ini':'2022-01-01','cov':round(100*cov.i.mean(),1),'covc':round(100*cov[cov.c].i.mean(),1),'ori':len(ORI)}
for k,O,f,r in R:
    if O==END: fc=r
    else: continue
    q=np.array(Q[k])[blk(np.arange(1,H+1))]; p=fc['Combinación']
    o3=ORI[-1]; ex=[x for x in R if x[0]==k and x[1]==o3][0][3]
    J['s'][k]=dict(**D[k],y=S[k].fillna(0).astype(int).tolist(),i1=(S[k].index[0]-pd.Timestamp('2022-01-01')).days,e=out[k],dm={m:dm(k,m,'Combinación') for m in MO[:-1]},fc=p.round().astype(int).tolist(),lo=(p*np.exp(-q)).round().astype(int).tolist(),hi=(p*np.exp(q)).round().astype(int).tolist(),bt={m:ex[m].round().astype(int).tolist() for m in MO})
from common import *
J['cp']=[[k[0].replace('linea ','').upper(),k[1],r] for k,r in C.items() if r]
J['tag']={str(d.date()):v for d,v in TAG.items() if d>=pd.Timestamp('2026-07-01')}
json.dump(J,open(ROOT/'visor'/'series.json','w'),ensure_ascii=False,separators=(',',':')); import os; print(os.path.getsize(ROOT/'visor'/'series.json'))
F=pd.Series(J['s']['red']['fc'],index=pd.date_range('2026-10-01',periods=90)); print(F.resample('ME').mean(),F.idxmin(),F.min(),F.idxmax(),F.max(),Q['red'])
