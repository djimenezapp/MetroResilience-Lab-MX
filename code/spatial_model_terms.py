"""Spatial models applied to the station effects of the explanatory model (163 stations, interchanges merged):
Moran and LISA, Gi*, scan statistic, kriging, GWR, station types and contiguous regions. -> results/spatial_model_terms.txt, cache/spatial_terms.pkl"""
from explanatory_model import *
import warnings; warnings.filterwarnings('ignore')
from scipy.spatial import cKDTree; from scipy.optimize import curve_fit; from scipy.sparse.csgraph import minimum_spanning_tree as mst, connected_components as cc; import scipy.sparse as sp
from sklearn.cluster import KMeans; from sklearn.metrics import silhouette_score, adjusted_rand_score; import statsmodels.api as sm
from mgwr.gwr import GWR; from mgwr.sel_bw import Sel_BW
rng = np.random.default_rng(42); C, I, E, A, _ = pickle.load(open(CACHE/'cns.pkl', 'rb')); a_, U, S_, z_, om_, k_ = pickle.load(open(CACHE/'cns_dyn.pkl', 'rb'))
st = pd.DataFrame(B['st']); nm = list(dict.fromkeys(st.n)); G = [np.where(st.n == q)[0] for q in nm]; N = len(nm); dem = np.nanmean(np.where(O, np.exp(Y), np.nan), 1)
CAL = KI >= 0; ES_ = np.array(ES) > 0; lo = A[(A.top == 'resto') & ~A.cal].i.value_counts().reindex(range(n), fill_value=0).values; opn = (O & ~CAL[None]).sum(1)
pc = lambda v: 100*(np.exp(v)-1); W_ = lambda v: np.array([np.average(v[g], weights=dem[g]) for g in G])
cal = lambda k: pc(np.nanmean(C['calendario'][:, KI == KS.index(k)], 1))
sem = np.stack([C['semana'][:, DOW == d][:, 0] for d in range(7)], 1); wd = sem[:, :5].mean(1)
D = pd.DataFrame(dict(sat=W_(pc(sem[:, 5]-wd)), sun=W_(pc(sem[:, 6]-wd)), feb=W_(cal('off_02Día de la Constitución')), gf=W_(cal('easter-2')), xmas=W_(cal('off_12Navidad')), mom=W_(cal('mothers_day')),
    sep=W_(pc(I['escuelas'][:, INS.index('SEP')])), unam=W_(pc(I['escuelas'][:, INS.index('UNAM')])), ipn=W_(pc(I['escuelas'][:, INS.index('IPN')])), loc=[100*lo[g].sum()/opn[g].sum() for g in G], kl=[lo[g].sum() for g in G], no=[opn[g].sum() for g in G], dem=[dem[g].sum() for g in G]), index=nm)
sg = 1.4826*np.nanmedian(np.abs(U), 1); D['sig'] = 100*W_(sg); lat = np.array([st.y[g].mean() for g in G]); lon = np.array([st.x[g].mean() for g in G]); XY = np.c_[(lon+99.1332)*111.32*np.cos(np.radians(19.4326)), (lat-19.4326)*110.57]; D['dc'] = np.hypot(*XY.T); D['ld'] = np.log10(D.dem); D['lat'], D['lon'] = lat, lon
K = 5; nn = cKDTree(XY).query(XY, K+1)[1][:, 1:]; W = np.zeros((N, N)); W[np.arange(N)[:, None], nn] = 1/K; ix = {q: i for i, q in enumerate(nm)}
AD = np.zeros((N, N))
for i in range(n):
    for j in ADJ[i]: AD[ix[st.n[i]], ix[st.n[j]]] = 1
AD = np.maximum(AD, AD.T); np.fill_diagonal(AD, 0); WN = AD/np.maximum(AD.sum(1, keepdims=True), 1); DD = np.hypot(XY[:, None, 0]-XY[None, :, 0], XY[:, None, 1]-XY[None, :, 1]); P = 9999
def bh(p, q=.05): o = np.argsort(p); m = len(p); k = np.where(p[o] <= q*np.arange(1, m+1)/m)[0]; r = np.zeros(m, bool); r[o[:k[-1]+1] if len(k) else []] = True; return r
out = {'D': D, 'XY': XY, 'AD': AD, 'mor': {}}; sc = lambda x: (x-x.mean())/x.std(); LAB = dict(sun='Sunday', feb='February holiday', gf='Good Friday', sep='SEP', unam='UNAM', ipn='IPN', loc='local anomalies', sig='margin')
for v in LAB:
    x = D[v].values; z = sc(x); per = [z[rng.permutation(N)] for _ in range(P)]; r = {}
    for t, w in (('knn', W), ('net', WN)): I0 = z@w@z/w.sum(); nl = np.array([q@w@q for q in per])/w.sum(); r[t] = (I0, (1+(nl >= I0).sum())/(P+1))
    lag = W@z; p = np.empty(N)
    for i in range(N): ot = np.delete(z, i); s = ot[np.argpartition(rng.random((P, N-1)), K, 1)[:, :K]].mean(1); p[i] = min(1, 2*(1+min((s >= lag[i]).sum(), (s <= lag[i]).sum()))/(P+1))
    sg_ = bh(p); q = np.where(z > 0, np.where(lag > 0, 1, 4), np.where(lag > 0, 3, 2)); out['mor'][v] = dict(**r, q=q, s=sg_)
    print('MORAN', LAB[v], 'knn', np.round(r['knn'], 4), 'net', np.round(r['net'], 4), 'LISA FDR HH', [nm[i] for i in np.where(sg_ & (q == 1))[0]], 'LL', [nm[i] for i in np.where(sg_ & (q == 2))[0]], 'mixed', [nm[i] for i in np.where(sg_ & (q > 2))[0]])
# dependencia espacial diaria antes y después del modelo
mg = lambda M: np.array([np.nanmean(np.where(np.isfinite(M[g]), M[g], np.nan), 0) for g in G]); dy = {}
ns = {'level and week': Y-sum(C[k] for k in ('nivel', 'semana')), 'known terms': Y-sum(v for k, v in C.items() if not k.startswith('pulso')), 'complete': E, 'surprise': U}
for k, M in ns.items():
    M = mg(np.asarray(M, float)); r = []
    for t in range(60, T):
        o = np.isfinite(M[:, t]); 
        if o.sum() < 100: r.append(np.nan); continue
        x = np.clip(M[o, t], *np.percentile(M[o, t], [2, 98])); x = sc(x); w = W[np.ix_(o, o)]; r.append(x@w@x/w.sum())
    dy[k] = np.array(r); print('DAILY MORAN', k, 'mean', np.nanmean(r).round(3), 'p10 p90', np.nanpercentile(r, [10, 90]).round(3))
out['dy'] = dy
# barrido espacial, conteo de anomalías locales
order = np.argsort(DD, 1); mx = int(.35*N); kk, no = D.kl.values.astype(float), D.no.values.astype(float)
def scan(k, m):
    c = np.cumsum(k[order], 1)[:, 1:mx]; e = np.cumsum((m*k.sum()/m.sum())[order], 1)[:, 1:mx]; t = k.sum()
    with np.errstate(all='ignore'): return np.where(c > e, c*np.log(c/e)+(t-c)*np.log(np.maximum(t-c, 1e-9)/(t-e)), 0)
l = scan(kk, no); nl = np.array([scan(kk[q], no[q]).max() for q in (rng.permutation(N) for _ in range(999))]); used = np.zeros(N, bool); out['scan'] = []
for f in np.argsort(-l, axis=None):
    i, j = np.unravel_index(f, l.shape); s = order[i, :j+2]
    if used[s].any(): continue
    if l[i, j] <= 0 or len(out['scan']) >= 4: break
    used[s] = True; rr = (kk[s].sum()/no[s].sum())/((kk.sum()-kk[s].sum())/(no.sum()-no[s].sum())); pv = (1+(nl >= l[i, j]).sum())/1000; out['scan'].append(dict(i=i, r=DD[i, s].max(), s=s, rr=rr, p=pv)); print('SCAN', nm[i], 'radius', DD[i, s].max().round(2), 'stations', len(s), 'RR', rr.round(2), 'p', pv, [nm[q] for q in s][:14])
# kriging, dejando una estación fuera
ex = lambda h, c0, c1, a: c0+c1*(1-np.exp(-h/a))
def krig(x):
    iu = np.triu_indices(N, 1); h = DD[iu]; g = .5*(x[iu[0]]-x[iu[1]])**2; b = np.linspace(0, 12, 13); m = np.digitize(h, b); H = [h[m == q].mean() for q in range(1, 13)]; V = [g[m == q].mean() for q in range(1, 13)]
    try: pr = curve_fit(ex, H, V, p0=(x.var()*.3, x.var()*.7, 3), bounds=(0, [np.inf, np.inf, 30]))[0]
    except Exception: pr = (x.var(), 0, 1)
    e = np.empty(N)
    for i in range(N):
        o = np.delete(np.argsort(DD[i]), 0)[:25]; M = np.ones((26, 26)); M[:25, :25] = ex(DD[np.ix_(o, o)], *pr); M[np.arange(25), np.arange(25)] = 0; M[25, 25] = 0; w = np.linalg.solve(M+np.diag([1e-9]*25+[0]), np.r_[ex(DD[i, o], *pr), 1]); e[i] = w[:25]@x[o]
    return e, pr
Xr = D[['ld', 'dc', 'sun']].values; Xz = (Xr-Xr.mean(0))/Xr.std(0)
for v in ('sun', 'feb', 'gf', 'unam', 'ipn', 'loc'):
    x = D[v].values; e, pr = krig(x); mean = (x.sum()-x)/(N-1); rm = lambda q: np.sqrt(np.mean((q-x)**2)); cols = [0, 1] if v == 'sun' else [0, 1, 2]; X = sm.add_constant(Xz[:, cols]); hat = X@np.linalg.solve(X.T@X, X.T); ol = x-(x-hat@x)/(1-np.diag(hat)); rk, _ = krig(x-hat@x)
    print('KRIGING LOO RMSE', v, 'mean', rm(mean).round(2), 'kriging', rm(e).round(2), 'regression', rm(ol).round(2), 'gain % kriging', round(100*(1-rm(e)/rm(mean))), 'gain % reg', round(100*(1-rm(ol)/rm(mean))), 'variogram', np.round(pr, 2)); out.setdefault('kr', {})[v] = (rm(mean), rm(e), rm(ol))
# GWR
out['gwr'] = {}; co = list(map(tuple, XY)); zI = lambda e: (lambda q: q@W@q/N)(sc(e))
for v in ('feb', 'gf', 'loc'):
    y = D[v].values.reshape(-1, 1); y = np.log1p(y) if v == 'loc' else y; ol = sm.OLS(y, sm.add_constant(Xz)).fit(); bw = Sel_BW(co, y, Xz).search(criterion='AICc'); r = GWR(co, y, Xz, bw).fit(); pk = 5; ac = ol.aic+2*pk*(pk+1)/(N-pk-1)+2; tv = r.filter_tvals()
    null = lambda e: (lambda I0: (1+sum(zI(e[rng.permutation(N)]) >= I0 for _ in range(1999)))/2000)(zI(e))
    er, eg = np.asarray(ol.resid), r.resid_response.ravel(); print('GWR', v, 'bw', bw, 'R2', round(ol.rsquared, 3), round(r.R2, 3), 'AICc', round(ac, 1), round(r.aicc, 1), 'Moran res', zI(er).round(3), null(er), zI(eg).round(3), null(eg), 'OLS b', ol.params.round(2), 'p', ol.pvalues.round(4), 'sig n', (tv != 0).sum(0), 'range', r.params.min(0).round(2), r.params.max(0).round(2)); out['gwr'][v] = dict(b=r.params, t=tv, r2=(ol.rsquared, r.R2), a=(ac, r.aicc), l=r.localR2.ravel())
# tipos y regiones
FE = ['sat', 'sun', 'feb', 'gf', 'mom', 'sep', 'unam', 'ipn', 'loc']; Q = D[FE].copy(); Q['loc'] = np.log1p(Q['loc']); Z = ((Q-Q.mean())/Q.std()).clip(-3, 3).values
sil = {k: round(float(silhouette_score(Z, KMeans(k, n_init=50, random_state=42).fit_predict(Z))), 3) for k in range(2, 9)}; print('SILHOUETTE', sil)
def fcm(Z, k, m=1.6): 
    c = KMeans(k, n_init=20, random_state=1).fit(Z).cluster_centers_
    for _ in range(300): d = np.maximum(((Z[:, None]-c)**2).sum(2), 1e-9); u = 1/((d[:, :, None]/d[:, None])**(1/(m-1))).sum(2); c = (u.T**m@Z)/(u.T**m).sum(1, keepdims=True)
    return u
from scipy.cluster.hierarchy import linkage, fcluster
for k in (3, 4, 5):
    l = KMeans(k, n_init=50, random_state=42).fit_predict(Z); od = np.argsort([D.sun[l == j].mean() for j in range(k)]); l = np.array([list(od).index(q) for q in l]); u = fcm(Z, k); wa = fcluster(linkage(Z, 'ward'), k, 'maxclust'); bt = [adjusted_rand_score(l[s_], KMeans(k, n_init=10, random_state=0).fit(Z[s_]).labels_) for s_ in (rng.choice(N, int(.8*N), False) for _ in range(50))]
    same = np.array([(l[nn[i]] == l[i]).mean() for i in range(N)]).mean(); pr = np.array([(q[nn] == q[:, None]).mean() for q in (l[rng.permutation(N)] for _ in range(999))]); print('TYPES', k, np.bincount(l), 'ARI fuzzy', round(adjusted_rand_score(l, u.argmax(1)), 2), 'ward', round(adjusted_rand_score(l, wa), 2), 'subsample', np.mean(bt).round(2), 'neighbours same type', same.round(3), 'chance', pr.mean().round(3), 'p', (1+(pr >= same).sum())/1000); print(D.assign(l=l).groupby('l')[FE+['dem', 'dc']].mean().round(1).to_string()); [print('  ', j, [nm[i] for i in np.where(l == j)[0]][:26]) for j in range(k)]; out.setdefault('ty', {})[k] = l
g_ = sp.lil_matrix((N, N)); 
for a, b in zip(*np.where(np.triu(AD))): g_[a, b] = np.linalg.norm(Z[a]-Z[b])+1e-6
Ed = [tuple(q) for q in np.array(mst(g_.tocsr()).nonzero()).T]; ssd = lambda s: ((Z[s]-Z[s].mean(0))**2).sum(); tot = ssd(np.arange(N)); comp = lambda e: cc(sp.csr_matrix((np.ones(len(e)), tuple(np.array(e).T)), shape=(N, N)), directed=False)[1]; print('components', cc(sp.csr_matrix(AD))[0]); out['sk'] = {}
for r in range(2, 9):
    best = None
    for e in Ed:
        R = [q for q in Ed if q != e]; l = comp(R); 
        if np.bincount(l).min() < 8: continue
        s = sum(ssd(np.where(l == j)[0]) for j in range(l.max()+1))
        if best is None or s < best[0]: best = (s, R, l)
    if best is None: break
    Ed = best[1]; out['sk'][r] = best[2]; nr = [];
    for _ in range(0): pass
    print('SKATER', r, 'explained %', round(100*(1-best[0]/tot), 1), 'k-means same k', round(100*(1-KMeans(r, n_init=20, random_state=0).fit(Z).inertia_/tot), 1), np.bincount(best[2]))
l = out['sk'][max(k for k in out['sk'] if k <= 6)]; print(D.assign(l=l).groupby('l')[FE+['dc']].mean().round(1).to_string()); [print('  ', j, [nm[i] for i in np.where(l == j)[0]][:20]) for j in range(l.max()+1)]
pickle.dump(out, open(CACHE/'spatial_terms.pkl', 'wb'))
