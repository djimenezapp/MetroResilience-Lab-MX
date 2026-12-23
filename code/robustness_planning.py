"""Article analyses: closure effect without the dominant station, destination of the lost demand by distance, planning windows."""
from explanatory_model import *
C, I, E, A, _ = pickle.load(open(CACHE/'cns.pkl', 'rb')); ye = np.exp(Y); near = lagged(); zz = NAMES.index(('2', 'Zócalo/Tenochtitlan')); wk = np.arange(T)//7
own = np.zeros((n, T), bool); own[:, 1:] |= runs[:, :-1] > 0; own[:, :-1] |= runs[:, 1:] > 0; base = sum(v for k, v in C.items() if k != 'vecinas'); r = Y-base; sh = (runs > 0) & (runs <= 60); rg = np.random.default_rng(0)
# 1. efecto en vecinas sin los cierres de Zócalo
def eff(m):
    g = [r[:, wk == w][m[:, wk == w]] for w in np.unique(wk[m.any(0)])]; b = [np.median(np.concatenate([g[j] for j in rg.integers(0, len(g), len(g))])) for _ in range(1000)]
    return (100*(np.exp([np.median(r[m]), *np.percentile(b, [2.5, 97.5])])-1)).round(1), int(m.sum()), int(m.any(1).sum()), len(g)
m0 = (near > 0) & np.isfinite(Y) & ~own; m1 = m0.copy(); m1[[j for j in ADJ[zz]]] = False; print('all', eff(m0)); print('without Zócalo neighbours', eff(m1))
for a, b in ((1, 1), (2, 7), (8, 60)):
    q = np.zeros_like(m0)
    for i in range(n):
        for j in ADJ[i]: q[i] |= sh[j] & (runs[j] >= a) & (runs[j] <= b)
    print('closure length', a, b, eff(m0 & q))
we_ = np.broadcast_to(DOW >= 5, m0.shape); print('weekday', eff(m0 & ~we_), 'weekend', eff(m0 & we_))
# 2. destino por distancia (km), con fechas placebo
st = pd.DataFrame(B['st']); X = np.c_[st.x*np.cos(np.radians(19.4))*111.32, st.y*110.6]; DD = np.hypot(X[:, None, 0]-X[None, :, 0], X[:, None, 1]-X[None, :, 1]); BINS = [(-1, 1.), (1., 2.), (2., 3.), (3., 5.)]
def rings(shift, bs, only=None):
    out = []
    for t in np.where(sh.any(0))[0]:
        cl = np.where(sh[:, t])[0]; u = t+shift
        if u >= T or (shift and sh[:, u].any()): continue
        if only == 'Z' and set(cl) != {zz}: continue
        if only == 'nZ' and zz in cl: continue
        d = DD[cl].min(0); d[cl] = 99; op = np.isfinite(Y[:, u]) & ~own[:, u]; ad = np.isin(np.arange(n), [j for x in cl for j in ADJ[x]]); x = np.where(op, ye[:, u]-np.exp(bs[:, u]), 0)
        out.append([u//7, np.exp(bs[cl, t]).sum(), x[ad & (d < 90)].sum(), *(x[(~ad) & (d > a) & (d <= b)].sum() for a, b in BINS)])
    return np.array(out)
b1 = sum(v for k, v in C.items() if k not in ('vecinas', 'pulso_linea'))
for nm, bs in (('with line shock', base), ('without line shock', b1)):
    for only in (None, 'Z', 'nZ'):
        for s in (0, 28, 56):
            q = rings(s, bs, only); W = np.unique(q[:, 0]); G = np.array([q[q[:, 0] == w][:, 1:].sum(0) for w in W]); f = lambda g: 100*g[1:]/g[0]; J = rg.integers(0, len(W), (1000, len(W))); bt = np.array([f(G[j].sum(0)) for j in J])
            print(nm, only, 'shift', s, 'days', len(q), 'adjacent|<1|1-2|2-3|3-5 km', f(G.sum(0)).round(1), 'lo', np.percentile(bt, 2.5, 0).round(1), 'hi', np.percentile(bt, 97.5, 0).round(1))
# 3. ventanas de planeación: entradas esperadas, 2025, sin choques
y25 = np.where(IDX.year == 2025)[0]; P = np.exp(sum(C[k] for k in ('nivel', 'semana', 'temporada', 'calendario', 'escuelas')))[:, y25]; k25 = KI[y25]; dw = DOW[y25]; es = np.array(ES)[:, y25] > 0; no = (k25 < 0) & ~es.any(0); ref = P[:, no & (dw < 5)].mean(1); nk = np.array([KS[k] if k >= 0 else '' for k in k25]); print('KS', KS)
W = {'Ordinary Saturday': no & (dw == 5), 'Ordinary Sunday': no & (dw == 6), 'Weekday, any school break': es.any(0) & (k25 < 0) & (dw < 5)}
for q in dict.fromkeys(nk): 
    if q: W[q] = nk == q
rows = {k: (100*(P[:, v].mean(1)/ref-1)) for k, v in W.items() if v.any()}; R = pd.DataFrame(rows).T; print(pd.DataFrame({'d': [int(W[k].sum()) for k in R.index], 'net': [round(100*(P[:, W[k]].mean(1).sum()/ref.sum()-1), 1) for k in R.index], 'p10': R.quantile(.1, axis=1).round(1), 'p50': R.median(axis=1).round(1), 'p90': R.quantile(.9, axis=1).round(1)}, index=R.index).to_string())
su, sa = R.loc['Ordinary Sunday'], R.loc['Ordinary Saturday']; print('sunday above weekday', int((su > 0).sum()), 'saturday above', int((sa > 0).sum()), 'su>-20', int((su > -20).sum())); o = np.argsort(-su.values); print([(NAMES[i], round(su[i])) for i in o[:10]], [(NAMES[i], round(su[i])) for i in o[-5:]])
for q in (('2', 'Zócalo/Tenochtitlan'), ('2', 'Allende'), ('3', 'Copilco'), ('5', 'Politécnico')): i = NAMES.index(q); print(q, round(ref[i]), R[i].round(0).to_dict())
# 4. contigua y a menos de 1 km, juntas; se guarda para la figura
S = {}
for only in (None, 'Z', 'nZ'):
    for s in (0, 28, 56, 84):
        q = rings(s, base, only); q = np.c_[q[:, :3], q[:, 3], q[:, 2]+q[:, 3], q[:, 4:]]; W = np.unique(q[:, 0]); G = np.array([q[q[:, 0] == w][:, 1:].sum(0) for w in W]); f = lambda g: 100*g[1:]/g[0]; J = rg.integers(0, len(W), (2000, len(W))); bt = np.array([f(G[j].sum(0)) for j in J]); S[only, s] = np.c_[f(G.sum(0)), np.percentile(bt, [2.5, 97.5], 0).T]; print('joint adjacent+<1km', only, s, 'days', len(q), S[only, s][2].round(1))
pickle.dump(S, open(CACHE/'rings.pkl', 'wb'))
nbr = [len([j for j in range(n) if j not in ADJ[i] and j != i and 0 <= DD[i, j] <= 1]) for i in range(n)]; print('other stations within 1 km, median', np.median(nbr), 'Zócalo', [(NAMES[j], round(DD[zz, j], 2)) for j in range(n) if DD[zz, j] <= 1])
bw = R.loc[['Ordinary Saturday', 'Ordinary Sunday']]; print('sunday lowest routine day', int((su < np.minimum(0, sa)).sum())); sb = np.array([(100*(P[:, no & (dw < 5)].mean(1)*0+1)) for _ in range(1)])
print('Good Friday below Sunday', int((R.loc['easter-2'] < su).sum()), 'school-break weekday vs weekday beyond -15%', int((R.loc['Weekday, any school break'] < -15).sum()), [NAMES[i] for i in np.where(R.loc['Weekday, any school break'] < -15)[0]][:20])
