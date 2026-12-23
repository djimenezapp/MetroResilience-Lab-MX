"""Eight outlier detectors on days (12 line deviations + spread) and stations (six traits) -> visor/atipicos.json
Hierarchical (average linkage), DBSCAN, k nearest neighbours, LOF, Isolation Forest, Mahalanobis, robust z and IQR."""
from common import *
import json,holidays
from scipy.cluster.hierarchy import linkage,fcluster,dendrogram,cophenet
from scipy.stats import chi2
from sklearn.cluster import DBSCAN; from sklearn.neighbors import NearestNeighbors,LocalOutlierFactor; from sklearn.ensemble import IsolationForest
from sklearn.covariance import MinCovDet; from sklearn.decomposition import PCA; from sklearn.metrics import average_precision_score,silhouette_score
LN=['1','2','3','4','5','6','7','8','9','A','B','12']; MT=['Jerárquico','DBSCAN','KNN','LOF','Isolation Forest','Mahalanobis','Z robusto','IQR']
def knee(v):
    s=np.sort(v); y=(s-s[0])/(s[-1]-s[0]); return float(s[np.argmax(np.linspace(0,1,len(s))-y)])
def join_height(Z,n):
    """Height at which each point joins the largest group."""
    size=np.ones(2*n-1); mem={i:[i] for i in range(n)}; h=np.zeros(n)
    for t,(a,b,d,_) in enumerate(Z):
        a,b=int(a),int(b); s,l=(a,b) if len(mem[a])<len(mem[b]) else (b,a); h[mem[s]]=d
        if len(mem[l])==1: h[mem[l]]=d
        mem[n+t]=mem.pop(l)+mem.pop(s)
    return h
def detect(X,u,k,small):
    n=len(X); S={};F={}; info={}
    Z=linkage(X,'average'); h=join_height(Z,n); cut=max(knee(h),1e-9); c=fcluster(Z,cut,'distance'); sz=np.bincount(c); S['Jerárquico']=h; F['Jerárquico']=sz[c]<small*n; info.update(cut=cut,h=np.sort(h)[::-1])
    kd=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X)[0][:,1:]; dk=kd[:,-1]; e=knee(dk); db=DBSCAN(eps=e,min_samples=k).fit(X); core=X[db.core_sample_indices_]
    S['DBSCAN']=NearestNeighbors(n_neighbors=1).fit(core).kneighbors(X)[0][:,0]; F['DBSCAN']=db.labels_==-1; info.update(eps=e,kd=np.sort(dk)[::-1],gr=int(db.labels_.max()+1))
    m=kd.mean(1); S['KNN']=m; F['KNN']=m>knee(m)
    lo=-LocalOutlierFactor(n_neighbors=2*k).fit(X).negative_outlier_factor_; S['LOF']=lo; F['LOF']=lo>1.5
    i=-IsolationForest(n_estimators=500,random_state=0).fit(X).score_samples(X); S['Isolation Forest']=i; F['Isolation Forest']=i>.6
    mc=MinCovDet(random_state=0).fit(X); d=mc.mahalanobis(X); S['Mahalanobis']=d; q=chi2.ppf(.999,X.shape[1]); F['Mahalanobis']=d>q*np.median(d)/chi2.ppf(.5,X.shape[1])
    z=np.abs(u-np.median(u))/(1.4826*np.median(np.abs(u-np.median(u)))); S['Z robusto']=z; F['Z robusto']=z>3.5
    a,b=np.percentile(u,[25,75]); S['IQR']=np.maximum(a-u,u-b)/(b-a); F['IQR']=S['IQR']>1.5
    return S,F,info
def tree(X,lab,cutk):
    Z=linkage(X,'ward'); c=fcluster(Z,cutk,'maxclust'); D=dendrogram(Z,no_plot=True); o=D['leaves']; return c,o,[[[round(v/10-.5,2) for v in a],[round(v,3) for v in b]] for a,b in zip(D['icoord'],D['dcoord'])]
M=pd.read_pickle(CACHE/'mad.pkl'); M['L']=M.linea.str.replace('linea ','').str.upper(); O=M[~M.closed.astype(bool)&(M.med>0)].copy(); O['r']=np.log(O.afluencia/O.med).clip(-3,3)
G=O.groupby(['fecha','L']).r.median().unstack()[LN]; q=O.groupby('fecha').r; sp=q.quantile(.9)-q.quantile(.1); G=G.loc['2022-02-07':]; net=G.median(axis=1); G=G.apply(lambda c:c.fillna(net)); G['disp']=sp.reindex(G.index)
E=ext_holidays().drop_duplicates('ds').set_index('ds').holiday.to_dict(); H={pd.Timestamp(d):v for d,v in holidays.country_holidays('MX',years=range(2022,2027)).items()}; cal=np.array([d in E or d in H for d in G.index]); X=G.values
tot=O.groupby('fecha').apply(lambda g:np.log(g.afluencia.sum()/g.med.sum())).reindex(G.index).values
S,F,I=detect(X,tot,10,.03); V=np.array([F[m] for m in MT]).sum(0); P=PCA(2).fit(X); pc=P.transform(X)
top=np.where(V>=5)[0]; best=None
sil={k:silhouette_score(X[top],fcluster(linkage(X[top],'ward'),k,'maxclust')) for k in range(3,9)}
if __name__=='__main__':
    for m in MT: print(m,int(F[m].sum()),'cal',round(100*cal[F[m]].mean()),'AP',round(average_precision_score(cal,S[m]),3),'recall',round(100*F[m][cal].mean()))
    print('votos',np.bincount(V),'>=5',len(top),'cal',cal[top].mean().round(2)); print('sil',{k:round(v,2) for k,v in sil.items()},I['cut'],I['eps'],I['gr'],P.explained_variance_ratio_)
    J=pd.DataFrame([[ (F[a]&F[b]).sum()/(F[a]|F[b]).sum() for b in MT] for a in MT],MT,MT).round(2); print(J.to_string())
    for i in top[~cal[top]]: print(G.index[i].date(),V[i],np.exp(tot[i])-1,G.iloc[i].round(2).tolist())
    for k in (4,5,6):
        c=fcluster(linkage(X[top],'ward'),k,'maxclust')
        for j in range(1,k+1): t=top[c==j]; print(k,j,len(t),(100*(np.exp(np.median(G.iloc[t,:12],0))-1)).round().astype(int).tolist(),round(G.disp.iloc[t].median(),2),[str(G.index[x].date()) for x in t][:14])
    # ---------- salida para el visor
    K5=5; c,o,seg=tree(X[top],None,K5); ch=np.exp(np.nan_to_num(G.iloc[:,:12].values))-1; tc=100*(np.exp(tot)-1)
    med=[np.median(tc[top[c==j]]) for j in range(1,K5+1)]; od=np.argsort(med); mp={o_+1:i for i,o_ in enumerate(od)}; ty=np.full(len(X),-1); ty[top]=[mp[a] for a in c]
    i0=pd.Timestamp('2022-01-01'); cv=lambda v,t:[round(float(x),4) for x in v[:t]]
    thr=lambda S_,F_:{m:round(float((S_[m][F_[m]].min()+S_[m][~F_[m]].max())/2) if m in('Jerárquico','DBSCAN') else float(S_[m][F_[m]].min()),4) if F_[m].any() else None for m in MT}
    J_=lambda F_:[[round(float((F_[a]&F_[b]).sum()/max(1,(F_[a]|F_[b]).sum())),2) for b in MT] for a in MT]
    dias=dict(i=[(d-i0).days for d in G.index],x=np.round(tc,1).tolist(),y=np.round(100*(np.exp(G.disp.values)-1)).tolist(),f=[int(sum(1<<k for k,m in enumerate(MT) if F[m][i])) for i in range(len(X))],v=V.tolist(),c=cal.astype(int).tolist(),
        cur={m:cv(np.sort(S[m])[::-1],400) for m in MT},n={m:int(F[m].sum()) for m in MT},pc={m:round(100*float(cal[F[m]].mean())) for m in MT},eps=round(I['eps'],3),kd=cv(I['kd'],400),cut=round(I['cut'],3),
        ty={str(int(i)):int(ty[i]) for i in top},tr=seg,le=[int(top[a]) for a in o],tp=[dict(n=int((ty==j).sum()),m=round(float(np.median(tc[ty==j]))),l=[round(100*float(np.median(ch[ty==j][:,q]))) for q in range(12)]) for j in range(K5)],
        nu=[[int(i),LN[int(np.argmax(np.abs(ch[i]-np.median(ch[i]))))],round(100*float(ch[i][np.argmax(np.abs(ch[i]-np.median(ch[i])))]))] for i in top[~cal[top]]],J=J_(F))
    d=pd.read_pickle(CACHE/'station_traits.pkl'); FE=['o','c','vs','ld','fs','cv']; Q=((d[FE]-d[FE].mean())/d[FE].std()).values; SS,FF,II=detect(Q,d.o.values,5,.03); VV=np.array([FF[m] for m in MT]).sum(0); cs,os_,sg=tree(Q,None,3); tt=np.where(VV>=4)[0]
    from scipy.cluster.hierarchy import linkage as _l
    ZA=_l(Q,'average'); D=dendrogram(ZA,no_plot=True)
    est=dict(f=[int(sum(1<<k for k,m in enumerate(MT) if FF[m][i])) for i in range(len(Q))],v=VV.tolist(),cur={m:cv(np.sort(SS[m])[::-1],163) for m in MT},n={m:int(FF[m].sum()) for m in MT},eps=round(II['eps'],3),kd=cv(II['kd'],163),cut=round(II['cut'],3),
        tr=[[[round(v/10-.5,2) for v in a],[round(v,3) for v in b]] for a,b in zip(D['icoord'],D['dcoord'])],le=D['leaves'],z=np.round(Q,1).tolist(),J=J_(FF))
    print('est',est['n'],np.bincount(VV)); print([(d.index[i] if not isinstance(d.index[i],(int,np.integer)) else i,int(VV[i]),Q[i].round(1).tolist()) for i in np.argsort(-VV)[:18]])
    print('tipos',dias['tp']); print('nuevos',[(str((i0+pd.Timedelta(days=dias['i'][a])).date()),l,p) for a,l,p in dias['nu']])
    json.dump(dict(m=MT,L=LN,d=dias,e=est),open(ROOT/'visor'/'atipicos.json','w'),ensure_ascii=False,separators=(',',':')); import os; print(os.path.getsize(ROOT/'visor'/'atipicos.json'))
    # 26 a 30 de diciembre contra el nivel de semanas previas
    dc=[(str(g.date()),round(float(tc[a])),int(V[a])) for a,g in enumerate(G.index) if g.month==12 and 26<=g.day<=30]; print(dc)
