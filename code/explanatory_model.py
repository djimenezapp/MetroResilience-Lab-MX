"""City-Network-Station (CNS) explanatory model of daily station entries.

log y[i,t] = level[i,t]                                  station: trend with 90-day knots, steps at reopenings and level changes
           + week[i,dow] + season[t] + dseason[i,t]      city: weekly and annual rhythm
           + calendar[i,k(t)]                            city: known dates, station effects shrunk to the network mean
           + weather and earthquakes[t]                  city: rain above 10 mm, days with magnitude >= 7
           + pulse_net[t]                                city: common shock, median over the other stations
           + neighbours[i,t]                             network: closures of adjacent stations, by station-specific response
           + pulse_line[l,t]                             network: median over the other stations of the line
           + own[i,t]                                    station: day before or after a closure (partial operation)
           + e[i,t]                                      not explained
Fitted by backfitting on clipped residuals. Closed days are excluded.
"""
import json, pickle, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from ts_stations import RAW, OPEN, NAMES, B, TAG, IDX, DAY, ROOT, CACHE, DATA, RES
n, T = len(NAMES), len(IDX); LINE = np.array([l for l, _ in NAMES]); DOW = IDX.dayofweek.values
O = np.array([OPEN[i].values for i in range(n)]); Y = np.where(O, np.log(np.array([RAW[i].values for i in range(n)]).clip(1)), np.nan)
tag = {d: k for d, k in TAG.items()}
for y in range(2022, 2027):
    for d in (26, 27, 28, 29, 30): tag.setdefault(pd.Timestamp(y, 12, d), 'year_end')
    for d in (3, 4, 5): tag.setdefault(pd.Timestamp(y, 1, d), 'year_start')
tag[pd.Timestamp('2026-06-11')] = 'world_cup'
# un feriado de fecha fija pega distinto si cae en fin de semana: lleva su propio efecto
FIX = {'off_12Navidad', 'off_01Año Nuevo', 'off_05Día del Trabajo', 'off_09Día de la Independencia', 'xmas_eve', 'nye', 'all_saints', 'all_souls', 'mothers_day', 'guadalupe', 'jan2', 'year_end', 'year_start', 'grito', 'epiphany', 'valentine', 'womens_day'}
if '--v1' not in sys.argv: tag = {d: (k+'|we' if k in FIX and d.dayofweek >= 5 else k) for d, k in tag.items()}
KT = pd.Series(IDX).map(tag); KS = sorted(KT.dropna().unique()); KI = KT.map({k: j for j, k in enumerate(KS)}).fillna(-1).astype(int).values
rain = pd.read_csv(DATA/'events'/'rain_open-meteo_daily.csv', parse_dates=['fecha']).set_index('fecha').mm.reindex(IDX).fillna(0).values
quake = np.isin(IDX, pd.to_datetime(['2022-09-19', '2022-09-22']))
# estaciones vecinas: contiguas en la misma línea y transbordos
ADJ = [[] for _ in range(n)]
for i in range(n-1):
    if LINE[i] == LINE[i+1]: ADJ[i].append(i+1); ADJ[i+1].append(i)
runs = np.zeros((n, T), int)   # largo del cierre al que pertenece cada día
for i in range(n):
    t = 0
    while t < T:
        if O[i, t]: t += 1; continue
        u = t
        while u < T and not O[i, u]: u += 1
        runs[i, t:u] = u-t; t = u
def lagged(shift=0):
    """Share of adjacent stations closed that day because of a closure of up to 60 days."""
    s = (runs > 0) & (runs <= 60); s = np.roll(s, shift, axis=1) if shift else s
    if shift: s[:, :shift] = False
    return np.array([s[a].any(axis=0) if a else np.zeros(T, bool) for a in ADJ]).astype(float)
CP = pickle.load(open(CACHE/'ts_desc.pkl', 'rb'))[1]; low = {(f'linea {l.lower()}', s.lower()): i for i, (l, s) in enumerate(NAMES)}
STEP = {i: [] for i in range(n)}
for k, v in CP.items():
    if k in low: STEP[low[k]] += [int((pd.Timestamp(d)-IDX[0]).days) for d, _ in v]
for i in range(n):
    for t in range(1, T):
        if O[i, t] and runs[i, t-1] >= 14: STEP[i].append(t)
tt = np.arange(T); KD = int(next((a[3:] for a in sys.argv if a.startswith('kd=')), 90)); KN = np.arange(0, T+KD, KD); SP = np.maximum(0, 1-np.abs(tt[:, None]-KN[None])/KD)
H = lambda K: np.column_stack([f(2*np.pi*k*tt/365.25) for k in range(1, K+1) for f in (np.sin, np.cos)]); H8, H3 = H(8), H(3)
DW = np.column_stack([(DOW == d).astype(float) for d in range(7)])-1/7
def clip(r):
    m = np.nanmedian(np.abs(r), axis=1, keepdims=True)*1.4826; return np.clip(r, -3*m, 3*m)
def ridge(A, y, lam): return np.linalg.solve(A.T@A+np.diag(lam), A.T@y)
def loo_median(R, groups):
    out = np.zeros_like(R)
    for g in groups:
        for i in g:
            q = [j for j in g if j != i]; out[i] = np.nan_to_num(np.nanmedian(R[q], axis=0))
    return out
def fit(use, near, it=6, pulses=True):
    """use: boolean mask of the days that may be used for estimation."""
    MU = np.nanmedian(np.where(use, Y, np.nan), axis=1, keepdims=True); Z = np.where(use, Y-MU, np.nan); C = {k: np.zeros((n, T)) for k in ('nivel', 'semana', 'temporada', 'calendario', 'clima', 'vecinas', 'parcial')}
    own = np.zeros((n, T)); own[:, 1:] += runs[:, :-1] > 0; own[:, :-1] += runs[:, 1:] > 0; own = (own > 0) & O
    info = {}
    for _ in range(it):
        tot = lambda k: sum(v for a, v in C.items() if a not in k)
        for i in range(n):
            s = STEP[i]; A = np.column_stack([SP]+[(tt >= t).astype(float)[:, None] for t in s]+[DW]); m = np.isfinite(Z[i]); r = Z[i]-tot(('nivel', 'semana'))[i]
            w = m; b = None; P = np.r_[np.full(SP.shape[1], .5), np.full(len(s), .05), np.full(7, .5)]
            for _r in range(2):
                b = ridge(A[w], r[w] if b is None else np.clip(r[w]-A[w]@b, -3*q, 3*q)+A[w]@b, P)
                q = 1.4826*np.median(np.abs(r[w]-A[w]@b))+1e-6
            k = SP.shape[1]+len(s); C['nivel'][i] = A[:, :k]@b[:k]; C['semana'][i] = DW@b[k:]
        r = Z-tot(('temporada',)); g = np.nanmedian(np.where(KI[None] < 0, r, np.nan), axis=0); m = np.isfinite(g); a = H8@ridge(H8[m], g[m], np.full(16, 1.)); r = clip(np.where(KI[None] < 0, r, np.nan)-a)
        for i in range(n): m = np.isfinite(r[i]); C['temporada'][i] = a+H3@ridge(H3[m], r[i][m], np.full(6, 60.))
        r = Z-tot(('calendario',)); c = np.zeros((n, T)); eff = np.zeros((n, len(KS))); net = np.zeros(len(KS))
        for k in range(len(KS)):
            d = np.where(KI == k)[0]; e = r[:, d]; c_n = np.isfinite(e).sum(1);
            if not c_n.any(): continue
            mu = np.nanmedian(e); mi = np.where(c_n > 0, np.nan_to_num(np.nanmean(e, axis=1)), mu)
            wi = np.nanmean(np.nanvar(e, axis=1, ddof=1)[c_n > 1]) if (c_n > 1).any() else np.inf
            be = max(np.nanvar(mi[c_n > 0])-wi/max(c_n.mean(), 1), 0) if np.isfinite(wi) else 0
            sh = be/(be+wi/np.maximum(c_n, 1)) if be > 0 else 0; eff[:, k] = mu+sh*(mi-mu)*(c_n > 0); net[k] = mu; c[:, d] = eff[:, [k]]
        pair = [(KS.index(k[:-3]), j) for j, k in enumerate(KS) if k.endswith('|we') and k[:-3] in KS]; gap = [net[b]-net[a] for a, b in pair if net[a] and net[b]]
        for a, b in pair:   # sin datos de esa combinación: se usa el efecto entre semana más la diferencia típica
            if net[b] == 0 and net[a] and gap: net[b] = net[a]+np.median(gap); eff[:, b] = eff[:, a]+np.median(gap); c[:, KI == b] = eff[:, [b]]
        C['calendario'] = c
        r = clip(Z-tot(('clima', 'vecinas', 'parcial'))); f = np.isfinite(r)
        w = np.nan_to_num(np.nanmean(r, axis=0)); X1 = np.column_stack([np.ones(T), (rain >= 10) & (rain < 20), rain >= 20, quake]).astype(float); bc = np.linalg.lstsq(X1, w, rcond=None)[0]; C['clima'] = np.tile(X1[:, 1:]@bc[1:], (n, 1))
        r = Z-tot(('vecinas', 'parcial')); x = near*(~own); mn = f & (x > 0); mu = np.nanmedian(np.where(mn, r, np.nan)); bn = np.zeros(n)
        for i in range(n): k = mn[i].sum(); bn[i] = mu+(k/(k+10))*(np.nanmedian(r[i][mn[i]])-mu) if k else 0
        C['vecinas'] = near*(~own)*bn[:, None]; mo = np.isfinite(Z) & own; po = np.nanmedian(np.where(mo, r, np.nan)); C['parcial'] = own*po
        info = dict(calendario=dict(zip(KS, net)), efecto=eff, clima=bc[1:], vecinas=bn, vec_red=mu, parcial=po, dias=mn.sum(1))
    C['nivel'] = C['nivel']+MU
    if pulses:
        R = Y-sum(C.values()); C['pulso_red'] = loo_median(R, [list(range(n))]); C['pulso_linea'] = loo_median(R-C['pulso_red'], [list(np.where(LINE == l)[0]) for l in dict.fromkeys(LINE)])
    return C, info
if __name__ == '__main__':
    near = lagged(); C, I = fit(O, near); E = Y-sum(C.values()); pickle.dump((C, I, E), open(CACHE/'cns.pkl', 'wb'))
    W = Y-np.nanmean(Y, axis=1, keepdims=True); m = np.isfinite(W); v = W[m].var(); GR = list(C)+['resto']; parts = {**C, 'resto': E}
    cen = lambda P: P-np.nanmean(np.where(m, P, np.nan), axis=1, keepdims=True)
    share = {k: 100*np.mean(cen(P)[m]*W[m])/v for k, P in parts.items()}; print('varianza dentro de estación', {k: round(x, 1) for k, x in share.items()}, round(sum(share.values()), 2))
    print('entre estaciones', round(100*np.var(np.nanmean(Y, axis=1))/(np.var(np.nanmean(Y, axis=1))+v), 1)); err = np.abs(np.exp(np.where(m, Y-E, np.nan))-np.exp(Y)); print('error', round(100*np.nansum(err)/np.nansum(np.exp(Y)), 2))
    print('calendario', {k: round(100*(np.exp(x)-1), 1) for k, x in I['calendario'].items()}); print('clima', (100*(np.exp(I['clima'])-1)).round(1), 'vecinas red', round(100*(np.exp(I['vec_red'])-1), 1), 'parcial', round(100*(np.exp(I['parcial'])-1), 1))
    o = np.argsort(-I['vecinas']); print([(NAMES[i], round(100*(np.exp(I['vecinas'][i])-1)), int(I['dias'][i])) for i in o if I['dias'][i] >= 20][:12]); print([(NAMES[i], round(100*(np.exp(I['vecinas'][i])-1)), int(I['dias'][i])) for i in o[::-1] if I['dias'][i] >= 20][:8])

    # validación: semanas completas fuera de muestra; los efectos del calendario se aprenden de otros años
    blk = np.arange(T)//7; f = np.random.default_rng(1).permutation(blk.max()+1)[blk]%10; PO = np.full((n, T), np.nan); PP = PO.copy(); PN = PO.copy()
    for k in range(10):
        te = f == k; c, _ = fit(O & ~te, near); obs = sum(v for a, v in c.items() if not a.startswith('pulso')); PO[:, te] = obs[:, te]; PP[:, te] = (obs+c['pulso_red']+c['pulso_linea'])[:, te]; PN[:, te] = (c['nivel']+c['semana'])[:, te]
    CAL = KI >= 0
    def q(P, d): a = m & d[None]; w = np.nansum(np.abs(np.exp(P[a])-np.exp(Y[a])))/np.exp(Y[a]).sum(); u = Y[a]-P[a]; assert np.isfinite(u).all(); return round(100*(1-(u@u)/((W[a]-0)@(W[a]))), 1), round(100*w, 1)
    for nm, P in (('nivel+semana', PN), ('observables', PO), ('con pulsos', PP)): print('CV', nm, 'todo', q(P, np.ones(T, bool)), 'calendario', q(P, CAL), 'ordinarios', q(P, ~CAL))
    # placebo: los mismos cierres desplazados 28, 56 y 84 días
    base = sum(v for k, v in C.items() if k != 'vecinas'); r = Y-base
    ow = np.zeros((n, T), bool); ow[:, 1:] |= runs[:, :-1] > 0; ow[:, :-1] |= runs[:, 1:] > 0
    for sh in (0, 28, 56, 84, 112):
        x = lagged(sh) > 0; x &= (near == 0) | (sh == 0); a = x & m & ~ow; print('placebo', sh, 'días', a.sum(), 'efecto mediano', round(100*(np.exp(np.median(r[a]))-1), 1), 'Allende', round(100*(np.exp(np.nanmedian(r[31][a[31]]))-1), 1) if a[31].any() else None)
    # atribución de las anomalías críticas: cambio de cada componente frente a los cinco mismos días previos
    FL = np.array([[c in '13' for c in DAY[str(i)]['f']] for i in range(n)]); an = np.argwhere(FL); K = [k for k in GR if k != 'semana']; D = []
    for i, t in an:
        p = [u for u in range(t-7, max(-1, t-7*16), -7) if O[i, u]][:5]
        if len(p) < 3: continue
        dy = Y[i, t]-np.median(Y[i, p]); z = np.array([parts[k][i, t]-np.median(parts[k][i, p]) for k in K]); D.append([i, t, dy, *z])
    A = pd.DataFrame(D, columns=['i', 't', 'd']+K); s_ = np.sign(A.d.values)[:, None]*A[K].values; A['top'] = np.array(K)[s_.argmax(1)]; A['cal'] = CAL[A.t]; A['y'] = IDX[A.t].year
    print(len(an), len(A)); print(pd.crosstab(A.top, A.cal, margins=True)); print('peso medio', (100*(s_.clip(0)/s_.clip(0).sum(1, keepdims=True)).mean(0)).round(1), K); A.to_pickle(CACHE/'cns_attr.pkl')
    # segundo nivel: por qué una estación responde más que otra
    st = pd.DataFrame(B['st']); wk = np.array([np.exp(np.nanmean(Y[i][DOW > 4]))/np.exp(np.nanmean(Y[i][DOW < 5])) for i in range(n)]); di = np.hypot((st.x+99.1332)*104.98, (st.y-19.4326)*110.57); X = np.column_stack([wk, np.log1p(di), np.log(st.m)]); X = (X-X.mean(0))/X.std(0); X = np.column_stack([np.ones(n), X])
    for k in ('easter-2', 'off_12Navidad', 'off_02Día de la Constitución', 'xmas_eve', 'world_cup'):
        e = I['efecto'][:, KS.index(k)]; b = np.linalg.lstsq(X, e, rcond=None)[0]; u = e-X@b; se = np.sqrt(np.diag(np.linalg.inv(X.T@X))*(u@u)/(n-4)); print(k, 'R2', round(1-(u@u)/np.sum((e-e.mean())**2), 2), 'b(fin de semana, distancia, tamaño)', b[1:].round(3), 't', (b/se)[1:].round(1), 'rango', (100*(np.exp(np.percentile(e, [5, 50, 95]))-1)).round())
    loc = A[(A.top == 'resto')]; print('anomalías locales', len(loc), 'alzas', round(100*(loc.d > 0).mean()), 'en ordinarios: alzas', round(100*(loc[~loc.cal].d > 0).mean())); c_ = loc[~loc.cal].i.value_counts(); print('concentración', round(100*c_.head(20).sum()/len(loc[~loc.cal])), [(NAMES[i], int(v)) for i, v in c_.head(12).items()])
    prev = set(zip(loc.i, loc.t)); print('con otra local en estación contigua el mismo día', round(100*np.mean([any((j, t) in prev for j in ADJ[i]) for i, t in zip(loc.i, loc.t)])), 'seguida del día anterior', round(100*np.mean([(i, t-1) in prev for i, t in zip(loc.i, loc.t)])))
    e2 = pd.Series(np.nanstd(E, axis=1)); o = e2.sort_values(ascending=False).index[:12]; print('más sin explicar', [(NAMES[i], round(e2[i], 2)) for i in o])
    pickle.dump((C, I, E, A, dict(share=share)), open(CACHE/'cns.pkl', 'wb'))
    # salida para el visor
    r3 = lambda v, k=3: [None if not np.isfinite(x) else round(float(x), k) for x in np.asarray(v, float)]
    pn = np.nan_to_num(np.nanmedian(Y-sum(C[k] for k in C if not k.startswith('pulso')), axis=0)); Rn = Y-sum(C[k] for k in C if not k.startswith('pulso'))-pn
    J = dict(k=KS, tag=KI.tolist(), net=r3(pn), lin={l: r3(np.nan_to_num(np.nanmedian(Rn[LINE == l], axis=0))) for l in dict.fromkeys(LINE)}, clima=r3(C['clima'][0]),
             s=[dict(n=r3(C['nivel'][i][::7]), w=r3([C['semana'][i][np.where(DOW == d)[0][0]] for d in range(7)]), t=r3(np.interp(np.arange(0, 366, 7), np.arange(366), C['temporada'][i][:366])), c=r3(I['efecto'][i]), v=round(float(I['vecinas'][i]), 3), d=np.where((C['vecinas'][i] != 0))[0].tolist(),
                     p=np.where(C['parcial'][i] != 0)[0].tolist(), x=round(float(wk[i]), 3), sd=round(float(1.4826*np.nanmedian(np.abs(E[i]))), 3)) for i in range(n)], par=round(float(I['parcial']), 3), share={k: round(float(v), 1) for k, v in share.items()}, top=A.top.value_counts().to_dict(), topo=A[~A.cal].top.value_counts().to_dict(), na=len(A))
    json.dump(J, open(ROOT/'visor'/'modelo.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    pd.DataFrame({'date_effect': KS, 'percent_change': [round(100*(np.exp(I['calendario'][k])-1), 1) for k in KS]}).to_csv(RES/'explanatory_calendar_effects.csv', index=False)
