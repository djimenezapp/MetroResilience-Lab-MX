"""Clustering for the article: (A) station types with seven algorithms and (B) types of atypical days. -> results/clustering.txt, cache/clustering.pkl"""
from explanatory_model import *
import warnings; warnings.filterwarnings('ignore')
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, HDBSCAN, SpectralClustering; from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score as ari; from sklearn.neighbors import NearestNeighbors
from scipy.cluster.hierarchy import linkage, fcluster, cophenet; from scipy.spatial.distance import pdist
rng = np.random.default_rng(42); S = pickle.load(open(CACHE/'spatial_terms.pkl', 'rb')); D = S['D']; nm = list(D.index); N = len(nm)
FE = ['sat', 'sun', 'feb', 'gf', 'mom', 'sep', 'unam', 'ipn', 'loc']; Q = D[FE].copy(); Q['loc'] = np.log1p(Q['loc']); Z = ((Q-Q.mean())/Q.std()).clip(-3, 3).values
def fcm(Z, k, m=1.6):
    c = KMeans(k, n_init=20, random_state=1).fit(Z).cluster_centers_
    for _ in range(300): d = np.maximum(((Z[:, None]-c)**2).sum(2), 1e-9); u = 1/((d[:, :, None]/d[:, None])**(1/(m-1))).sum(2); c = (u.T**m@Z)/(u.T**m).sum(1, keepdims=True)
    return u
AL = {'k-means': lambda Z, k: KMeans(k, n_init=30, random_state=0).fit_predict(Z), 'Ward': lambda Z, k: AgglomerativeClustering(k).fit_predict(Z), 'Average linkage': lambda Z, k: AgglomerativeClustering(k, linkage='average').fit_predict(Z),
      'Fuzzy c-means': lambda Z, k: fcm(Z, k).argmax(1), 'Gaussian mixture': lambda Z, k: GaussianMixture(k, covariance_type='diag', n_init=10, random_state=0, reg_covar=1e-2).fit_predict(Z), 'Spectral': lambda Z, k: SpectralClustering(k, affinity='nearest_neighbors', n_neighbors=10, random_state=0, assign_labels='kmeans').fit_predict(Z)}
ref = S['ty'][3]; res = {}; SUB = [rng.choice(N, int(.8*N), False) for _ in range(40)]
for a, f in AL.items():
    for k in range(2, 7):
        l = f(Z, k); st_ = np.mean([ari(l[s], f(Z[s], k)) for s in SUB]) if k in (3, 4) else np.nan
        res[a, k] = (silhouette_score(Z, l), davies_bouldin_score(Z, l), calinski_harabasz_score(Z, l), np.bincount(l).min(), st_, ari(l, ref) if k == 3 else np.nan, np.bincount(l))
        print(f'{a:16s} k={k} sil {res[a,k][0]:.2f} DB {res[a,k][1]:.2f} CH {res[a,k][2]:.0f} min {res[a,k][3]} stability {st_:.2f} ARI ref {res[a,k][5]:.2f} sizes {res[a,k][6]}')
L3 = np.stack([AL[a](Z, 3) for a in AL]); co = np.mean([(l[:, None] == l[None]) for l in L3], 0); same = [co[i][ref == ref[i]].mean() for i in range(N)]
print('mean co-membership inside type', [round(np.mean([same[i] for i in np.where(ref == j)[0]]), 2) for j in range(3)], 'least settled', [(nm[i], round(same[i], 2), int(ref[i])) for i in np.argsort(same)[:12]])
kd = np.sort(NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:, 10]); y = (kd-kd[0])/(kd[-1]-kd[0]); eps = kd[np.argmax(np.linspace(0, 1, N)-y)]
db = DBSCAN(eps=eps, min_samples=10).fit_predict(Z); hb = HDBSCAN(min_cluster_size=8, min_samples=5).fit_predict(Z); 
print('DBSCAN eps', eps.round(2), 'groups', db.max()+1, 'noise', [(nm[i], int(ref[i])) for i in np.where(db < 0)[0]]); print('HDBSCAN groups', np.unique(hb, return_counts=True))
print('cophenetic', cophenet(linkage(Z, 'average'), pdist(Z))[0].round(2), 'ward', cophenet(linkage(Z, 'ward'), pdist(Z))[0].round(2)); far = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:, 1:].mean(1); print('KNN most isolated', [(nm[i], far[i].round(1)) for i in np.argsort(-far)[:12]])
# ---- B. días
from outliers import detect, MT
LN = ['1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', '12']; R = Y-sum(C_ for k, C_ in pickle.load(open(CACHE/'cns.pkl', 'rb'))[0].items() if k in ('nivel', 'semana', 'temporada')); R = np.where(O, R, np.nan)
G = np.stack([np.nanmedian(R[LINE == l], 0) for l in LN], 1); net = np.nanmedian(R, 0); G = np.where(np.isfinite(G), G, net[:, None]); sp_ = np.nanpercentile(R, 90, 0)-np.nanpercentile(R, 10, 0); X = np.c_[G, sp_]; ok = np.isfinite(X).all(1); print('days', ok.sum(), T)
Sc, Fl, info = detect(X[ok], net[ok], 10, .03); V = np.zeros(T, int); V[ok] = np.array([Fl[m] for m in MT]).sum(0); cal = KI >= 0; esc = np.array(ES).max(0) > 0
for m in MT: q = np.zeros(T, bool); q[ok] = Fl[m]; print('detector', m, q.sum(), 'calendar %', round(100*cal[q].mean()))
top = np.where(V >= 5)[0]; print('consensus', len(top), 'calendar', cal[top].sum()); H = G[top]; Lk = linkage(np.c_[H, sp_[top]], 'ward'); XT = np.c_[H, sp_[top]]
for k in range(2, 8): l = fcluster(Lk, k, 'maxclust'); km = KMeans(k, n_init=30, random_state=0).fit_predict(XT); print('days k', k, 'sil ward', round(silhouette_score(XT, l), 2), 'kmeans', round(silhouette_score(XT, km), 2), 'ARI', round(ari(l, km), 2), np.bincount(l)[1:])
for k in (4, 5, 6):
    l = fcluster(Lk, k, 'maxclust'); print('===', k)
    for j in range(1, k+1):
        t = top[l == j]; print(j, len(t), 'cal', cal[t].sum(), 'net %', round(100*(np.exp(np.median(net[t]))-1)), 'lines', dict(zip(LN, (100*(np.exp(np.median(G[t], 0))-1)).round().astype(int).tolist())), 'spread', np.median(sp_[t]).round(2)); print('    ', [(str(IDX[x].date()), KS[KI[x]] if KI[x] >= 0 else '-') for x in t][:26])
pickle.dump(dict(Z=Z, res=res, ref=ref, co=co, db=db, top=top, Lk=Lk, G=G, net=net, sp=sp_, cal=cal, same=same), open(CACHE/'clustering.pkl', 'wb'))
