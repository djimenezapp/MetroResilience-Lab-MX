"""Work-destination stations inside the commuting type, their zones and tests with signals not used to form them. -> results/work_zones.txt, cache/work_zones.pkl"""
from explanatory_model import *
from sklearn.cluster import KMeans; from sklearn.metrics import silhouette_score, adjusted_rand_score as ari; from scipy.cluster.hierarchy import linkage, fcluster; from scipy.stats import mannwhitneyu
O_ = pickle.load(open(CACHE/'spatial_terms.pkl', 'rb')); D = O_['D'].copy(); nm = list(D.index); ty = O_['ty'][3]; X = O_['XY']; st = pd.DataFrame(B['st']); C = pickle.load(open(CACHE/'cns.pkl', 'rb'))[0]
G = [np.where(st.n == q)[0] for q in nm]; S = np.array([np.where(O[g].all(0), np.where(O[g], np.exp(Y[g]), 0).sum(0), np.nan) for g in G]); dw = IDX.dayofweek.values; esc = np.abs(C['escuelas']).max(0) > 0; base = (KI < 0) & ~esc
med = lambda m: np.array([np.nanmedian(s[m]) for s in S]); mid = med(base & np.isin(dw, (1, 2, 3))); D['mid'] = mid; D['fri'] = 100*(med(base & (dw == 4))/mid-1); D['sunday'] = med(base & (dw == 6))
t = list(IDX).index(pd.Timestamp('2026-06-11')); ref = [u for u in range(t-70, t) if dw[u] == 3 and base[u]]; D['wc'] = 100*(S[:, t]/np.nanmedian(S[:, ref], 1)-1)
F = ['sat', 'sun', 'feb']; w = np.where(ty == 1)[0]; Q = D.iloc[w]; Z = ((Q[F]-Q[F].mean())/Q[F].std()).values; rng = np.random.default_rng(0)
for k in (2, 3, 4, 5):
    l = KMeans(k, n_init=50, random_state=0).fit_predict(Z); h = fcluster(linkage(Z, 'ward'), k, 'maxclust'); s = [ari(l[i], KMeans(k, n_init=10, random_state=0).fit_predict(Z[i])) for i in (rng.choice(len(w), 90, False) for _ in range(100))]; print('k', k, 'silhouette', round(silhouette_score(Z, l), 2), 'ARI with Ward', round(ari(l, h), 2), 'stability', round(np.mean(s), 2), np.bincount(l))
l = KMeans(3, n_init=50, random_state=0).fit_predict(Z); o = np.argsort([Q['sun'].values[l == j].mean() for j in range(3)]); L = np.array([list(o).index(j) for j in l]); D['level'] = -1; D.iloc[w, D.columns.get_loc('level')] = L
V = ['mid', 'sat', 'sun', 'feb', 'fri', 'wc', 'xmas', 'unam', 'ipn', 'sep', 'dc']; pd.set_option('display.width', 220, 'display.max_columns', 30); print(D.iloc[w].groupby('level')[V].median().round(1)); print('other types', D[D.level < 0].groupby(ty[D.level < 0])[V].median().round(1))
W0 = D.level.values == 0; R = (ty == 1) & ~W0; print('work destinations', W0.sum(), D[W0].sort_values('sun')[['mid', 'sat', 'sun', 'fri', 'wc']].round(0).to_string())
for v in ('fri', 'wc', 'xmas', 'unam', 'ipn', 'sep'): a, b = D[v][W0].dropna(), D[v][R].dropna(); print('test', v, round(a.median(), 1), round(b.median(), 1), 'p', mannwhitneyu(a, b).pvalue.round(5), 'n', len(a), len(b))
d = np.hypot(X[:, None, 0]-X[None, :, 0], X[:, None, 1]-X[None, :, 1]); i = np.where(W0)[0]
nn = lambda j: np.sort(d[np.ix_(j, j)], 1)[:, 1].mean(); ob = nn(i); pe = np.array([nn(rng.choice(w, len(i), False)) for _ in range(9999)]); print('mean nearest distance', ob.round(2), 'random', pe.mean().round(2), 'p', (1+(pe <= ob).sum())/10000)
for r in (1.2, 1.5, 1.8): z = fcluster(linkage(X[i], 'single'), r, 'distance'); print('zones at', r, 'km', [[nm[i[j]] for j in np.where(z == q)[0]] for q in np.unique(z) if (z == q).sum() > 1], 'alone', [nm[i[j]] for j in range(len(i)) if (z == z[j]).sum() == 1])
print('weekday entries', D.mid[W0].sum().round(), 'share weekday', round(100*D.mid[W0].sum()/D.mid.sum(), 1), 'share Sunday', round(100*D.sunday[W0].sum()/D.sunday.sum(), 1)); print('corr sun-fri in commuting', Q[['sun', 'fri', 'wc']].join(D[[]]).corr('spearman').round(2).to_string())
pickle.dump(D, open(CACHE/'work_zones.pkl', 'wb'))
