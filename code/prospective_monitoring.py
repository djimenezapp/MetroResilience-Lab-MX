"""Two analyses for the article.
1. Month-by-month monitoring from October 2025: every month the CNS model, residual dynamics and margins are re-estimated with
   earlier days only, the level is carried forward and each day is scored with what was observed up to the day before.
2. Retained demand: share of the entries lost at closed stations that reappears at adjacent stations.
"""
import sys, pickle, numpy as np, pandas as pd, time
from explanatory_model import *
near = lagged(); m0 = np.isfinite(Y); we = DOW >= 5
def step(E, a, s0):
    Z = np.clip(np.nan_to_num(E/s0), -4, 4); L1 = np.roll(Z, 1, 1); L7 = np.roll(Z, 7, 1); c_ = np.cumsum(np.c_[np.zeros((n, 1)), Z], 1); LW = np.zeros_like(Z); LW[:, 7:] = (c_[:, 7:T]-c_[:, :T-7])/7
    return s0*(a[0]*L1+a[1]*L7+a[2]*LW)
F = np.full((n, T), np.nan); ZL = F.copy(); ZC = F.copy(); FN = F.copy(); ob = O.copy(); OWN0 = runs.copy()
t0 = time.time()
for c0 in pd.date_range('2025-10-01', '2026-09-01', freq='MS'):
    c = int((c0-IDX[0]).days); e = int((c0+pd.offsets.MonthBegin(1)-IDX[0]).days); e = min(e, T)
    use = O.copy(); use[:, c:] = False
    steps = {i: list(v) for i, v in STEP.items()}
    for i in STEP: STEP[i][:] = [s for s in STEP[i] if s < c-14]   # solo cambios visibles con dos semanas de datos
    C, I = fit(use, near, pulses=False)
    for i in STEP: STEP[i][:] = steps[i]
    # el nivel se arrastra: el último nudo se estima con pocos datos, así que se usa la mediana reciente del residuo
    lv = C['nivel'].copy(); lv[:, c:] = lv[:, [c-1]]; S_ = lv+sum(v for k, v in C.items() if k not in ('nivel', 'parcial'))
    prev = np.zeros((n, T), bool); prev[:, 1:] = runs[:, :-1] > 0; S_ = S_+prev*I['parcial']    # solo el día posterior a un cierre: el anterior no se conoce
    R = Y-S_
    # sin choques comunes: sorpresa total. con choques comunes del mismo día: sorpresa local
    for loc in (0, 1):
        Q = R
        if loc: g = loo_median(R, [list(range(n))]); Q = R-g-loo_median(R-g, [list(np.where(LINE == l)[0]) for l in dict.fromkeys(LINE)])
        a, U, S, z, om, k = dynamics(Q, c); s0 = 1.4826*np.nanmedian(np.abs(Q[:, :c]), axis=1, keepdims=True); p = step(Q, a, s0)
        (ZL if loc else ZC)[:, c:e] = ((Q-p)/S/k[1])[:, c:e]
        if not loc: F[:, c:e] = (S_+p)[:, c:e]
        else: FN[:, c:e] = (Y-Q+p)[:, c:e]
    print(c0.date(), round(time.time()-t0), 's', flush=True)
te = np.isfinite(F) & m0; ye = np.exp(Y)
# pronósticos simples de referencia
nv = np.full((n, T), np.nan); md = nv.copy()
for i in range(n):
    for t in np.where(te[i])[0]:
        q = [u for u in range(t-7, max(-1, t-7*12), -7) if O[i, u]][:5]
        if q: nv[i, t] = ye[i, q[0]]; md[i, t] = np.median(ye[i, q])
te &= np.isfinite(nv); CAL = KI >= 0
def w(P, s): a = te & s[None]; return round(100*np.nansum(np.abs(P[a]-ye[a]))/ye[a].sum(), 2)
for nm, s in (('all', np.ones(T, bool)), ('ordinary', ~CAL), ('calendar', CAL)): print('WAPE one day ahead', nm, 'CNS', w(np.exp(F), s), 'same day last week', w(nv, s), 'weekday median', w(md, s), 'n', int((te & s[None]).sum()))
for nm, Z in (('total', ZC), ('local', ZL)):
    f = (np.abs(Z) > 1) & te
    print('alerts', nm, int(f.sum()), 'rate', round(100*f.sum()/te.sum(), 2), 'ordinary', round(100*f[:, ~CAL].sum()/te[:, ~CAL].sum(), 2), 'calendar', round(100*f[:, CAL].sum()/te[:, CAL].sum(), 2), 'weekend', round(100*f[:, we].sum()/te[:, we].sum(), 2), 'per station p5/50/95', (100*np.percentile(f.sum(1)/te.sum(1), [5, 50, 95])).round(1), 'rises', round(100*np.mean(Y[f] > (F if nm == 'total' else FN)[f])))
    d = pd.Series(f.sum(0)/np.maximum(te.sum(0), 1), IDX).sort_values(ascending=False).head(10); print({str(k.date()): round(100*v) for k, v in d.items()})
wk = (np.abs(ZL) > 1) & te; print('local alerts per day, median', np.median(wk.sum(0)[te.any(0)]), 'p90', np.percentile(wk.sum(0)[te.any(0)], 90))
# eventos fechados en prensa
ev = pd.read_csv(DATA/'events'/'events.csv'); print(ev.tipo.value_counts().to_dict(), ev.alcance.value_counts().head(20).to_dict())
pickle.dump((F, FN, ZC, ZL, te, nv, md), open(CACHE/'monitor.pkl', 'wb'))
# 2 demanda retenida
C, I, E, A, _ = pickle.load(open(CACHE/'cns.pkl', 'rb')); full = {k: v for k, v in C.items()}
base = sum(v for k, v in C.items() if k not in ('vecinas', 'parcial')); sh = (runs > 0) & (runs <= 60)
own = np.zeros((n, T), bool); own[:, 1:] |= runs[:, :-1] > 0; own[:, :-1] |= runs[:, 1:] > 0
rows = []
for t in np.where(sh.any(0))[0]:
    cl = np.where(sh[:, t])[0]; left = set(cl)
    while left:   # bloques de estaciones contiguas cerradas
        q = [left.pop()]; 
        for x in q: 
            for y_ in ADJ[x]:
                if y_ in left: left.remove(y_); q.append(y_)
        nb = {j for x in q for j in ADJ[x] if O[j, t] and not own[j, t]}
        if not nb: continue
        lost = np.exp(base[q, t]).sum(); nb = list(nb); gain = (ye[nb, t]-np.exp(base[nb, t])).sum(); rows.append((t, tuple(sorted(q)), len(q), lost, gain, len(nb), np.exp(base[nb, t]).sum()))
D = pd.DataFrame(rows, columns=['t', 'q', 'k', 'lost', 'gain', 'nb', 'exp']); print('closure block-days', len(D), 'distinct blocks', D.q.nunique()); D['wk'] = D.t//7
def rt(d): return 100*d.gain.sum()/d.lost.sum()
rg = np.random.default_rng(0)
def ci(d): g = [x for _, x in d.groupby('wk')]; b = [rt(pd.concat([g[j] for j in rg.integers(0, len(g), len(g))])) for _ in range(1000)]; return np.percentile(b, [2.5, 97.5]).round(1)
print('retained share', round(rt(D), 1), ci(D), 'lost per day', round(D.lost.sum()/D.t.nunique())); s1 = D[D.k == 1]; print('single-station', len(s1), round(rt(s1), 1), ci(s1)); s2 = D[D.k > 1]; print('blocks', len(s2), round(rt(s2), 1), ci(s2))
g = D.groupby('q').agg(days=('t', 'size'), lost=('lost', 'sum'), gain=('gain', 'sum')).sort_values('days', ascending=False).head(12)
for q, r in g.iterrows(): print([NAMES[x] for x in q][:4], len(q), int(r.days), 'lost/day', round(r.lost/r.days), 'retained', round(100*r.gain/r.lost))
zl = [i for i, (l, s) in enumerate(NAMES) if s.startswith('Zócalo')][0]; z = D[D.q == (zl,)]; print('Zócalo', len(z), rt(z).round(1), ci(z)); D.to_pickle(CACHE/'retained.pkl')
