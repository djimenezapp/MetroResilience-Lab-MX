"""Técnicas espaciales de SIGES aplicadas a 163 estaciones del Metro (interconexiones unidas)."""
import json,numpy as np,pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree,Voronoi,ConvexHull
from scipy.optimize import curve_fit
from shapely.geometry import MultiPoint,Polygon,Point
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score,adjusted_rand_score
rng=np.random.default_rng(42); VIS=Path(__file__).resolve().parents[1]/'visor'
B=json.load(open(VIS/'base.json')); ST=B['st']; L=[json.load(open(VIS/'lineas'/f'{l}.json')) for l in dict.fromkeys(s['l'] for s in ST)]
SER={int(k):v for d in L for k,v in d.items()}; T=len(B['tag']); cal=np.array([t!='' for t in B['tag']]); dow=pd.date_range('2022-01-01',periods=T).dayofweek.values
names=list(dict.fromkeys(s['n'] for s in ST)); G=[[i for i,s in enumerate(ST) if s['n']==n] for n in names]; n=len(names); print('n',n)
vs=next(p for p in B['prof'] if p['t']=='Viernes Santo')['v']
rows=[]
for g in G:
    R=np.array([SER[i]['r'] for i in g],float); F=np.array([[int(c) for c in SER[i]['f']] for i in g]); op=F!=4; cr=((F&1)==1)&op; o=~cal
    m=np.where(op,R,np.nan); w=np.array([ST[i]['m'] for i in g],float); day=np.nansum(m,0); ok=op.any(0); wd=ok&(dow<5)&o; we=ok&(dow>=5)&o
    v=[(vs[i],ST[i]['m']) for i in g if vs[i] is not None]
    rows.append(dict(lat=np.mean([ST[i]['y'] for i in g]),lon=np.mean([ST[i]['x'] for i in g]),ko=cr[:,o].sum(),no=op[:,o].sum(),kc=cr[:,cal].sum(),nc=op[:,cal].sum(),dem=day[ok].mean(),fs=day[we].mean()/day[wd].mean(),vs=np.average([a for a,_ in v],weights=[b for _,b in v]),lin=len(g),cv=day[wd].std()/day[wd].mean()))
d=pd.DataFrame(rows); d['o']=100*d.ko/d.no; d['c']=100*d.kc/d.nc; d['ld']=np.log10(d.dem)
XY=np.c_[(d.lon+99.1332)*111.32*np.cos(np.radians(19.4326)),(d.lat-19.4326)*110.57]; d['dc']=np.hypot(*XY.T)
VAR={'o':d.o.values,'c':d.c.values,'v':d.vs.values,'d':d.ld.values}
nn=cKDTree(XY).query(XY,7)[1][:,1:]; K=5; W=np.zeros((n,n)); 
for i in range(n): W[i,nn[i,:K]]=1/K
idx={nm:i for i,nm in enumerate(names)}; A=np.zeros((n,n)); by={}
for s in ST: by.setdefault(s['l'],[]).append(idx[s['n']])
edges=sorted({tuple(sorted(e)) for a in by.values() for e in zip(a,a[1:])}); 
for a,b in edges: A[a,b]=A[b,a]=1
WR=A/A.sum(1,keepdims=True)
def bh(p,q=.05):
    o=np.argsort(p); m=len(p); k=np.where(p[o]<=q*np.arange(1,m+1)/m)[0]; r=np.zeros(m,bool)
    if len(k): r[o[:k[-1]+1]]=True
    return r
out={'n':names,'y':d.lat.round(5).tolist(),'x':d.lon.round(5).tolist(),'li':[[ST[i]['l'] for i in g] for g in G],'dem':d.dem.round().astype(int).tolist(),'ed':edges,'val':{'o':d.o.round(2).tolist(),'c':d.c.round(1).tolist(),'v':d.vs.round(1).tolist(),'d':d.dem.round().astype(int).tolist()}}
P=9999; print(d[['o','c','vs','ld','fs','cv','dc']].describe().round(2))
# --- Moran, LISA, Gi*
out['mor']={}
for k,x in VAR.items():
    z=(x-x.mean())/x.std(); I=lambda M,z=z:(z*(M@z)).sum()/M.sum()
    ob,orr=I(W),I(WR); pm=np.array([(lambda q:((q*(W@q)).sum()/n,(q*(WR@q)).sum()/n))(z[rng.permutation(n)]) for _ in range(P)])
    lag=W@z; li=z*lag; Ws=np.zeros((n,n)); Ws[W>0]=1; np.fill_diagonal(Ws,1); g=(Ws@x-(K+1)*x.mean())/(x.std()*np.sqrt((n*(K+1)-(K+1)**2)/(n-1)))
    p=np.empty(n); pg=np.empty(n)
    for i in range(n):
        ot=np.delete(z,i); s=ot[np.argsort(rng.random((P,n-1)),1)[:,:K]].mean(1); p[i]=(1+min((s>=lag[i]).sum(),(s<=lag[i]).sum()))/(P+1)*2; 
        pg[i]=p[i]   # con el valor propio fijo, Gi* y el rezago ordenan igual las permutaciones; se corrige abajo
        t=ot  # Gi*: permutación total, incluye el valor propio
    tot=np.argsort(rng.random((P,n)),1)[:,:K+1]; sm=np.sort(z[tot].mean(1)); gm=(Ws@z)/(K+1); pg=2*np.minimum(1+P-np.searchsorted(sm,gm,'left'),1+np.searchsorted(sm,gm,'right'))/(P+1)
    p=np.minimum(p,1);pg=np.minimum(pg,1); sg=bh(p); sh=bh(pg)
    q=np.where(z>0,np.where(lag>0,1,4),np.where(lag>0,3,2)) # 1 AA 2 BB 3 BA 4 AB
    out['mor'][k]=dict(I=round(ob,3),p=round((1+(pm[:,0]>=ob).sum())/(P+1),4),Ir=round(orr,3),pr=round((1+(pm[:,1]>=orr).sum())/(P+1),4),z=z.round(2).tolist(),lag=lag.round(2).tolist(),q=[int(a) if b else 0 for a,b in zip(q,sg)],q05=[int(a) if b<.05 else 0 for a,b in zip(q,p)],g=g.round(2).tolist(),gs=[int(np.sign(a)) if b else 0 for a,b in zip(g,sh)],g05=[int(np.sign(a)) if b<.05 else 0 for a,b in zip(g,pg)])
    M=out['mor'][k]; print('\n',k,'I',M['I'],M['p'],'red',M['Ir'],M['pr'],'LISA fdr',{t:[names[i] for i in range(n) if M['q'][i]==t] for t in (1,2,3,4)},'\n p05',np.bincount(M['q05'],minlength=5),'\n Gi fdr hot',[names[i] for i in range(n) if M['gs'][i]>0],'cold',[names[i] for i in range(n) if M['gs'][i]<0])
# --- kriging, IDW, KNN
hull=MultiPoint(XY).convex_hull.buffer(1.5); minx,miny,maxx,maxy=hull.bounds; step=.55; gx=np.arange(minx,maxx,step); gy=np.arange(miny,maxy,step)
cells=[(i,j) for i in range(len(gx)) for j in range(len(gy)) if hull.contains(Point(gx[i],gy[j]))]; Q=np.array([(gx[i],gy[j]) for i,j in cells]); DD=np.hypot(XY[:,None,0]-XY[None,:,0],XY[:,None,1]-XY[None,:,1]); DQ=np.hypot(Q[:,None,0]-XY[None,:,0],Q[:,None,1]-XY[None,:,1])
mod={'esférico':lambda h,c0,c,a:c0+c*np.where(h<a,1.5*h/a-.5*(h/a)**3,1),'exponencial':lambda h,c0,c,a:c0+c*(1-np.exp(-3*h/a)),'gaussiano':lambda h,c0,c,a:c0+c*(1-np.exp(-3*(h/a)**2))}
iu=np.triu_indices(n,1); out['kr']={'step':step,'x0':-99.1332,'y0':19.4326,'c':[[round(float(a),2),round(float(b),2)] for a,b in Q],'v':{}}
def ok(D,xx,gam,D0):
    m=len(xx); M=np.ones((m+1,m+1)); M[:m,:m]=gam(D); np.fill_diagonal(M[:m,:m],0); M[m,m]=0; R=np.ones((m+1,D0.shape[0])); R[:m]=gam(D0.T); R[:m][D0.T<1e-9]=0; s=np.linalg.solve(M,R); return s[:m].T@xx,np.sqrt(np.maximum((s*R).sum(0),0))
for k,x in VAR.items():
    h=DD[iu]; sv=.5*(x[iu[0]]-x[iu[1]])**2; e=np.arange(0,13,1.); H=[];S=[];N=[]
    for a,b in zip(e,e[1:]):
        m=(h>a)&(h<=b)
        if m.sum()>30: H.append(h[m].mean());S.append(sv[m].mean());N.append(int(m.sum()))
    H,S,N=map(np.array,(H,S,N)); best=None
    for nm,f in mod.items():
        try: pr,_=curve_fit(f,H,S,p0=[S[0]*.5,x.var()*.7,5],sigma=1/np.sqrt(N),bounds=([0,0,.8],[x.var()*2,x.var()*3,25]),maxfev=20000)
        except Exception: continue
        ss=(N*(f(H,*pr)-S)**2).sum()
        if best is None or ss<best[0]: best=(ss,nm,pr)
    _,nm,pr=best; gam=lambda h:mod[nm](h,*pr); pred,sd=ok(DD,x,gam,DQ)
    E={'ok':[],'idw':[],'med':[]}; kn={j:[] for j in range(1,21)}
    for i in range(n):
        t=np.delete(np.arange(n),i); q,_=ok(DD[np.ix_(t,t)],x[t],gam,DD[i:i+1][:,t]); w=1/np.maximum(DD[i,t],.05)**2; E['ok'].append(q[0]-x[i]);E['idw'].append((w*x[t]).sum()/w.sum()-x[i]);E['med'].append(x[t].mean()-x[i]); od=t[np.argsort(DD[i,t])]
        for j in kn: kn[j].append(x[od[:j]].mean()-x[i])
    rm=lambda e:float(np.sqrt(np.mean(np.square(e)))); kc=[rm(kn[j]) for j in kn]; kb=int(np.argmin(kc))+1
    f=(lambda v:10**v) if k=='d' else (lambda v:v)
    out['kr']['v'][k]=dict(p=[round(float(f(v)),2 if k=='o' else 1) if k!='d' else int(f(v)) for v in pred],s=[round(float(v),3) for v in sd],h=H.round(2).tolist(),g=S.round(4).tolist(),m=nm,pr=[round(float(v),4) for v in pr],e=dict(med=round(rm(E['med']),4),ok=round(rm(E['ok']),4),idw=round(rm(E['idw']),4),knn=round(min(kc),4)),k=kb)
    print('krig',k,nm,pr.round(3),out['kr']['v'][k]['e'],'k',kb,'mejora %',round(100*(1-rm(E['ok'])/rm(E['med'])),1))
# --- Voronoi
far=np.array([[-200,-200],[200,-200],[0,300],[-200,200],[200,200]]); V=Voronoi(np.r_[XY,far]); po=[];ar=[]
for i in range(n):
    p=Polygon(V.vertices[V.regions[V.point_region[i]]]).intersection(hull); po.append([[round(a,2),round(b,2)] for a,b in p.exterior.coords]); ar.append(round(p.area,2))
out['vo']={'p':po,'a':ar}; print('vor',sorted(zip(ar,names))[-5:],np.median(ar))
# --- PCA, k-medias, Fuzzy C-Means
FE=['o','c','vs','ld','fs','cv']; d.to_pickle(VIS.parent/'cache'/'station_traits.pkl'); Z=((d[FE]-d[FE].mean())/d[FE].std()).values; pc=PCA(2).fit(Z); U=pc.transform(Z); sil={k:silhouette_score(Z,KMeans(k,n_init=50,random_state=42).fit_predict(Z)) for k in range(2,9)}; print('sil',{a:round(b,3) for a,b in sil.items()},pc.explained_variance_ratio_,dict(zip(FE,pc.components_.T.round(2).tolist())))
def fcm(Z,k,m=2):
    C=KMeans(k,n_init=50,random_state=42).fit(Z).cluster_centers_
    for _ in range(300):
        D=np.maximum(np.linalg.norm(Z[:,None]-C[None],axis=2),1e-9); u=1/((D[:,:,None]/D[:,None,:])**(2/(m-1))).sum(2); C2=(u**m).T@Z/(u**m).sum(0)[:,None]
        if np.abs(C2-C).max()<1e-7: break
        C=C2
    return u
out['cl']={'pc':U.round(2).tolist(),'ev':(100*pc.explained_variance_ratio_).round(1).tolist(),'sil':[round(sil[k],3) for k in range(2,9)],'k':{}}
for k in (3,4,5):
    lab=KMeans(k,n_init=50,random_state=42).fit_predict(Z); u=fcm(Z,k); od=np.argsort([-d.dem[lab==j].mean() for j in range(k)]); mp={o:i for i,o in enumerate(od)}; l=np.array([mp[a] for a in lab]); u=u[:,od]
    pf=d.assign(l=l).groupby('l')[['o','c','vs','dem','fs','cv','lin']].mean(); pf['n']=np.bincount(l); print(k,'ARI',round(adjusted_rand_score(l,u.argmax(1)),3),'memb',u.max(1).mean().round(2)); print(pf.round(3)); [print(j,[names[i] for i in np.where(l==j)[0]][:22]) for j in range(k)]
    out['cl']['k'][k]=dict(l=l.tolist(),u=u.max(1).round(2).tolist(),ari=round(adjusted_rand_score(l,u.argmax(1)),2),pf=pf.round(3).values.tolist())
# --- SKATER sobre la red
Zs=Z
import scipy.sparse as sp; from scipy.sparse.csgraph import minimum_spanning_tree as mst,connected_components as cc
C=sp.lil_matrix((n,n)); 
for a,b in edges: C[a,b]=np.linalg.norm(Zs[a]-Zs[b])+1e-6
print('comp red',cc(sp.csr_matrix(A))[0]); E=[tuple(e) for e in np.array(mst(C.tocsr()).nonzero()).T]; ssd=lambda ix:((Zs[ix]-Zs[ix].mean(0))**2).sum(); curve=[ssd(np.arange(n))]; labs={}
def comp(E): return cc(sp.csr_matrix((np.ones(len(E)),tuple(np.array(E).T)),shape=(n,n)),directed=False)[1]
for r in range(2,9):
    best=None
    for e in E:
        R=[x for x in E if x!=e]; l=comp(R); cnt=np.bincount(l)
        if cnt.min()<8: continue
        s=sum(ssd(np.where(l==j)[0]) for j in range(l.max()+1))
        if best is None or s<best[0]: best=(s,R,l)
    if best is None: break
    curve.append(best[0]);E=best[1];labs[r]=best[2]; print('skater',r,round(best[0]/curve[0],3),np.bincount(best[2]))
out['sk']={'c':[round(c/curve[0],3) for c in curve],'k':{}}
for r in (4,6,8):
    if r in labs:
        l=labs[r]; od=np.argsort([-(l==j).sum() for j in range(r)]); l=np.array([list(od).index(a) for a in l]); pf=d.assign(l=l).groupby('l')[['o','c','vs','dem','fs']].mean(); pf['n']=np.bincount(l); out['sk']['k'][r]=dict(l=l.tolist(),pf=pf.round(3).values.tolist())
        if r==6: print(pf.round(2)); [print(j,[names[i] for i in np.where(l==j)[0]][:14]) for j in range(r)]
# --- Kulldorff
out['ku']={}
order=np.argsort(DD,1)
def scan(k,N):
    c=np.cumsum(k[order],1);e=np.cumsum((N*k.sum()/N.sum())[order],1);t=k.sum();mx=int(.35*n); c=c[:,2:mx];e=e[:,2:mx]
    with np.errstate(all='ignore'): l=np.where(c>e,c*np.log(c/e)+(t-c)*np.log(np.maximum(t-c,1e-9)/(t-e)),0)
    return l
for k,(a,b) in {'o':(d.ko.values.astype(float),d.no.values.astype(float)),'c':(d.kc.values.astype(float),d.nc.values.astype(float))}.items():
    l=scan(a,b); null=[]
    for _ in range(999): q=rng.permutation(n); null.append(scan(a[q],b[q]).max())
    null=np.array(null); used=np.zeros(n,bool); res=[]
    for f in np.argsort(-l,axis=None)[:200000]:
        i,j=np.unravel_index(f,l.shape); s=order[i,:j+3]
        if l[i,j]<=0 or used[s].any(): continue
        pv=(1+(null>=l[i,j]).sum())/1000
        if pv>.2 or len(res)>=3: break
        used[s]=True; rr=(a[s].sum()/b[s].sum())/((a.sum()-a[s].sum())/(b.sum()-b[s].sum())); res.append(dict(i=int(i),r=round(float(DD[i,s].max()),2),s=[int(v) for v in s],rr=round(rr,2),k=int(a[s].sum()),e=round(float(b[s].sum()*a.sum()/b.sum())),p=round(pv,3),llr=round(float(l[i,j]),1)))
    out['ku'][k]=res; print('scan',k,[(names[r['i']],r['r'],len(r['s']),r['rr'],r['p'],r['llr']) for r in res])
# --- GWR
from mgwr.gwr import GWR; from mgwr.sel_bw import Sel_BW
import statsmodels.api as sm
out['gw']={}; Xr=d[['ld','dc','fs']].values; Xz=(Xr-Xr.mean(0))/Xr.std(0)
for k in ('o','c','v'):
    y=VAR[k].reshape(-1,1); co=list(map(tuple,XY)); ols=sm.OLS(y,sm.add_constant(Xz)).fit(); bw=Sel_BW(co,y,Xz).search(criterion='AICc'); r=GWR(co,y,Xz,bw).fit(); a=n; pk=5; aicc=ols.aic+2*pk*(pk+1)/(n-pk-1)+2
    zr=lambda e:(lambda q:(q*(W@q)).sum()/n)((e-e.mean())/e.std()); mr=zr(np.asarray(ols.resid)); mg=zr(r.resid_response.ravel()); tv=r.filter_tvals()
    print('gwr',k,'bw',bw,'R2 ols',round(ols.rsquared,3),'gwr',round(r.R2,3),'AICc',round(aicc,1),round(r.aicc,1),'Moran res',round(mr,3),round(mg,3),'OLS b',ols.params.round(2),ols.pvalues.round(3),'sig',(tv!=0).sum(0),r.params.min(0).round(2),r.params.max(0).round(2))
    out['gw'][k]=dict(bw=int(bw),r2=[round(float(ols.rsquared),2),round(float(r.R2),2)],a=[round(float(aicc),1),round(float(r.aicc),1)],m=[round(float(mr),3),round(float(mg),3)],b=[round(float(v),2) for v in ols.params],p=[round(float(v),4) for v in ols.pvalues],c=r.params[:,1:].round(2).T.tolist(),t=(tv[:,1:]!=0).astype(int).T.tolist(),l=r.localR2.ravel().round(2).tolist())
json.dump(out,open(VIS/'espacial.json','w'),separators=(',',':'),ensure_ascii=False)
