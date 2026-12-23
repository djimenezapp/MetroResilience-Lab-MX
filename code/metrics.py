from evaluation import *
P=pd.read_parquet(CACHE/'preds.parquet'); MOD=['station','lookup','rf','xgb_cal','xgb']
P['cal']=P.fecha.isin(list(TAG)); OR=sorted(o for o in P[P.proto=='exante'].O.unique() if o!=pd.Timestamp('2026-07-31')); OR=pd.DatetimeIndex(OR)
P['lead']=OR.searchsorted(P.fecha)-OR.searchsorted(P.O)   # band 1 = most recent origin (1-2 months), 2 = 3-4, 3 = 5-6
P.loc[(P.fecha>'2026-08-31')&(P.proto=='exante')&(P.O!='2026-07-31'),'lead']+=1
def intra(y,s,dow):
    a=[];u=[]
    for d in range(7):
        m=dow==d
        if y[m].sum()>0: a.append(AP(y[m],s[m])); u.append(AUC(y[m],s[m]))
    return np.mean(a),np.mean(u)
def decomp(q,s):
    g=q.assign(s=q[s]).groupby('fecha'); w=[]; 
    for _,z in g:
        k=z.y.sum()
        if 0<k<len(z): w.append((AUC(z.y,z.s),k))
    w=np.array(w); return (w[:,0]*w[:,1]).sum()/w[:,1].sum()
def boot(q,models,n=400):
    q=q.sort_values('fecha'); wk=(q.fecha.rank(method='dense').astype(int)-1)//7; idx=[g.index.values for _,g in q.groupby(wk)]; rng=np.random.default_rng(0)
    y=q.y.values; pos={v:i for i,v in enumerate(q.index)}; W=wk.values; out={m:[] for m in models}
    for _ in range(n):
        c=np.bincount(rng.integers(0,W.max()+1,W.max()+1),minlength=W.max()+1)[W].astype(float)
        for m in models: out[m].append((AP(y,q[m].values,sample_weight=c),AUC(y,q[m].values,sample_weight=c)))
    return {m:np.percentile(np.array(v),[2.5,97.5],axis=0) for m,v in out.items()},{m:np.array(v) for m,v in out.items()}
R=[]
def table(q,name,ci=False):
    b,raw=boot(q,MOD) if ci else (None,None)
    for m in MOD:
        s=q[m].values; y=q.y.values; ap,au=AP(y,s),AUC(y,s); ia,iu=intra(y,s,q.dow.values); R.append(dict(set=name,model=m,n=len(q),prev=y.mean(),AP=ap,AUC=au,AP_dow=ia,AUC_dow=iu,within_day=decomp(q,m),**({'AP_lo':b[m][0,0],'AP_hi':b[m][1,0],'AUC_lo':b[m][0,1],'AUC_hi':b[m][1,1]} if ci else {})))
    if ci:
        for a_,b_ in (('xgb','lookup'),('xgb','xgb_cal')): 
            d=raw[a_][:,0]-raw[b_][:,0]; print(name,a_,'-',b_,'AP diff CI',np.percentile(d,[2.5,50,97.5]).round(4))
for v in 'AB':
    q=P[(P.v==v)&(P.proto=='insample')]; table(q,f'{v} insample Sep25-Sep26'); table(q[q.fecha<='2026-07-31'],f'{v} insample Sep25-Jul26')
    E=P[(P.v==v)&(P.proto=='exante')&(P.O!='2026-07-31')]
    L1=E[E.lead==1].reset_index(drop=True); print(v,'lead1 dups',L1.duplicated(['fecha']+KEY).sum(),L1.fecha.min(),L1.fecha.max())
    table(L1,f'{v} exante lead1 all',True); table(L1[L1.fecha>='2025-09-01'],f'{v} exante lead1 Sep25+')
    table(L1[~L1.cal].reset_index(drop=True),f'{v} exante lead1 ordinary',True); table(L1[L1.cal],f'{v} exante lead1 calendar')
    table(L1[L1.fecha!='2026-06-11'],f'{v} exante lead1 exWC')
    c=E[(E.fecha>='2025-05-01')&(E.fecha<='2026-08-31')]   # days reachable from all three lead bands
    for l in (1,2,3): table(c[c.lead==l],f'{v} lead{l} May25-Aug26')
    # frozen-detector critical on calendar days and forecast accuracy
    for l in (1,2,3):
        z=c[c.lead==l]; 
        for nm,zz in (('all',z),('cal',z[z.cal]),('ord',z[~z.cal])):
            print(v,'lead',l,nm,'WAPE',round((zz.afluencia-zz.yhat).abs().sum()/zz.afluencia.sum(),4),'cov',round(((zz.afluencia>=zz.yhat_lower)&(zz.afluencia<=zz.yhat_upper)).mean(),4),'bias',round((zz.yhat-zz.afluencia).sum()/zz.afluencia.sum(),4),'frozen crit',round(zz.y_frozen.mean(),4))
    z=L1; print(v,'frozen crit L1 cal',z[z.cal].y_frozen.mean(),'ord',z[~z.cal].y_frozen.mean(),'WAPE cal',(z[z.cal].afluencia-z[z.cal].yhat).abs().sum()/z[z.cal].afluencia.sum(),'ord',(z[~z.cal].afluencia-z[~z.cal].yhat).abs().sum()/z[~z.cal].afluencia.sum())
    hw=z[z.fecha.map(lambda d:TAG.get(d,'')).str.startswith('easter-')&(z.fecha.map(lambda d:TAG.get(d,'')).isin(['easter-1','easter-2','easter-3']))]; print('Triduum',hw.y_frozen.mean(),(hw.afluencia-hw.yhat).abs().sum()/hw.afluencia.sum())
    # network budget: top 1%, 5% station-days
    for m in MOD:
        k=int(.01*len(z)); top=z.assign(r=z[m]+1e-9*np.random.default_rng(0).random(len(z))).nlargest(k,'r'); print(v,m,'P@1%',round(top.y.mean(),3),'recall',round(top.y.sum()/z.y.sum(),3),'days',top.fecha.nunique(),'share cal',round(top.cal.mean(),2))
T=pd.DataFrame(R); T.to_csv(RES/'results_metrics.csv',index=False); pd.set_option('display.width',250); print(T.drop(columns=[c for c in T if c.endswith(('_lo','_hi'))]).round(3).to_string()); print(T[T.AP_lo.notna()][['set','model','AP','AP_lo','AP_hi','AUC','AUC_lo','AUC_hi']].round(3).to_string())

P[['v','proto','O','lead','fecha','cal']+KEY+['y','y_frozen','afluencia','yhat','yhat_lower','yhat_upper']+MOD].to_parquet(CACHE/'preds_lead.parquet')
