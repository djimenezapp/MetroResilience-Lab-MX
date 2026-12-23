"""One-day-ahead benchmark for the CNS model: gradient boosting with recent ridership, calendar, school and closure variables,
re-estimated every month on earlier days only. Also week-resampled intervals for every model."""
from explanatory_model import *
from xgboost import XGBRegressor
F, FN, ZC, ZL, te, nv, md = pickle.load(open(CACHE/'monitor.pkl', 'rb')); near = lagged(); CAL = KI >= 0
D = pd.DataFrame(Y.T); lag = lambda k: D.shift(k).values.T
same = np.stack([lag(7*k) for k in range(1, 9)]); 
with np.errstate(all='ignore'): m5 = np.nanmedian(same[:5], 0); m8 = np.nanmedian(same, 0)
dv = Y-m5; dl = lambda k: pd.DataFrame(dv.T).shift(k).values.T
w7 = pd.DataFrame(dv.T).shift(1).rolling(7, min_periods=1).mean().values.T
prev = np.zeros((n, T)); prev[:, 1:] = runs[:, :-1] > 0; G = lambda v: np.broadcast_to(np.asarray(v, float)[None], (n, T))
pv = np.r_[-1, KI[:-1]]; P = np.full((n, T), np.nan); st = np.broadcast_to(np.arange(n, dtype=float)[:, None], (n, T)); ln = np.broadcast_to(pd.factorize(LINE)[0].astype(float)[:, None], (n, T))
for c0 in pd.date_range('2025-10-01', '2026-09-01', freq='MS'):
    c = int((c0-IDX[0]).days); e = min(int((c0+pd.offsets.MonthBegin(1)-IDX[0]).days), T)
    # efecto pasado de cada fecha: red y estación, solo con días anteriores al mes
    past = dv[:, :c]; net = {k: np.nanmedian(past[:, KI[:c] == k]) for k in range(len(KS)) if (KI[:c] == k).any()}
    dn = np.array([net.get(k, np.nan) if k >= 0 else 0. for k in KI]); own = np.zeros((n, T))
    for k in net: own[:, KI == k] = np.nan_to_num(np.nanmean(past[:, KI[:c] == k], axis=1), nan=net[k])[:, None]
    X = np.stack([m5, m8, lag(1), dl(1), dl(2), dl(7), w7, G(DOW), G(IDX.dayofyear), G(CAL), G(KI), G(np.r_[0, CAL[:-1]]), G(dn), own, G(ES[0]), G(ES[1]), G(ES[2]), near, prev, st, ln], -1)
    ok = np.isfinite(Y) & np.isfinite(m5); tr = ok.copy(); tr[:, c:] = False; tr[:, :70] = False; q = ok.copy(); q[:, :c] = False; q[:, e:] = False
    g = XGBRegressor(n_estimators=600, max_depth=8, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=20, objective='reg:absoluteerror', tree_method='hist', n_jobs=2, random_state=0)
    g.fit(X[tr], dv[tr]); P[q] = m5[q]+g.predict(X[q])
ye = np.exp(Y); te &= np.isfinite(P); wk = np.arange(T)//7; rg = np.random.default_rng(0); M = dict(CNS=np.exp(F), XGBoost=np.exp(P), lastweek=nv, median=md); W_ = np.unique(wk[te.any(0)]); B_ = rg.integers(0, len(W_), (2000, len(W_)))
for nm, s in (('all', np.ones(T, bool)), ('ordinary', ~CAL), ('calendar', CAL)):
    a = te & s[None]; den = np.array([ye[:, wk == w][a[:, wk == w]].sum() for w in W_]); R = {}
    for k, v in M.items():
        num = np.array([np.abs(v-ye)[:, wk == w][a[:, wk == w]].sum() for w in W_]); R[k] = num[B_].sum(1)/den[B_].sum(1)*100; print(nm, k, round(100*num.sum()/den.sum(), 2), np.percentile(R[k], [2.5, 97.5]).round(2), 'n', int(a.sum()))
    print('   CNS - XGBoost', np.percentile(R['CNS']-R['XGBoost'], [2.5, 97.5]).round(2))
pickle.dump(P, open(CACHE/'monitor_xgb.pkl', 'wb'))
