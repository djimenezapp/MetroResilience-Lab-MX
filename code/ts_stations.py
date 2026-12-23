"""Forecasting models of ts_models.py applied to each of the 195 station series.

Seven quarterly origins, 90 non-overlapping days each, plus the final forecast from the last date.
Closed days are filled with the same weekday of the previous week for fitting and are never scored.
A series is skipped at an origin when more than half of its last 60 days are closed.
"""
import sys, time, pickle
import ts_models as T
from ts_models import *
B = json.load(open(ROOT/'visor'/'base.json'))
NAMES = [(s['l'], s['n']) for s in B['st']]
DAY = {}
for p in (ROOT/'visor'/'lineas').glob('*.json'): DAY.update(json.load(open(p)))
IDX = pd.date_range('2022-01-01', periods=len(B['tag']))
RAW = {i: pd.Series(DAY[str(i)]['r'], index=IDX, dtype=float) for i in range(len(NAMES))}
OPEN = {i: pd.Series([c != '4' for c in DAY[str(i)]['f']], index=IDX) & (RAW[i] > 0) for i in RAW}
# registros de prueba antes de una reapertura: hasta 60 días después de un cierre de 14 días o más,
# con menos de 5% de lo que entra en las ocho semanas siguientes. Se tratan como cierre.
TEST = {}
for i in RAW:
    shut = ~OPEN[i]; long = shut.rolling(14, min_periods=14).sum().eq(14).rolling(60, min_periods=1).max().astype(bool); TEST[i] = OPEN[i] & False
    for _ in range(4):
        nx = RAW[i].where(OPEN[i])[::-1].rolling(56, min_periods=7).median()[::-1].shift(-1); t = OPEN[i] & long & (RAW[i] < .05*nx); TEST[i] |= t; OPEN[i] = OPEN[i] & ~t
def clean_station(y):
    i = y.name; y = np.log(y.where(OPEN[i].reindex(y.index)))
    y = y[y.first_valid_index():]
    for _ in range(200):
        if not y.isna().any(): break
        y = y.fillna(y.shift(7))
    return y.ffill()
for i in RAW: RAW[i].name = i
T.S = RAW; T.clean = clean_station; S = RAW
CL = T.CL = {i: clean_station(RAW[i]) for i in RAW}
ORI = list(pd.date_range('2024-12-31', '2026-06-30', freq='QE'))
usable = lambda i, O: OPEN[i][:O].iloc[-60:].mean() >= .5 and (O-CL[i].index[0]).days > 400
def one(i, O): return T.fit_all(i, O)
def limits(i, O):
    y = CL[i][:O].iloc[-730:]; return np.exp(y.min())/2, np.exp(y.max())*2
def diverged(i, O, p):
    a, b = limits(i, O); return not np.isfinite(p).all() or p.min() < a or p.max() > b
def refit(i, O, m):
    """SARIMA and harmonic ARMA can give explosive roots; those fits are repeated with stationarity enforced."""
    y = clean_station(RAW[i][:O]); K = dict(enforce_stationarity=True, enforce_invertibility=True)
    if m == 'SARIMA': p = SARIMAX(y.values, order=(2, 0, 1), seasonal_order=(0, 1, 1, 7), **K).fit(disp=0, maxiter=60).forecast(H)
    else:
        f = pd.date_range(O+pd.Timedelta(days=1), periods=H); yy = y.iloc[-1096:]; tg = pd.Series(yy.index).map(TAG).dropna().unique().tolist(); A = X(yy.index, yy.index[0], tg)
        b = np.linalg.solve(A.T@A+np.diag([0, 0]+[0]*6+[1.]*8+[.3]*len(tg)), A.T@yy.values)
        p = X(f, yy.index[0], tg)@b+SARIMAX(yy.values-A@b, order=(2, 0, 1), seasonal_order=(1, 0, 0, 7), **K).fit(disp=0, maxiter=60).forecast(H)
    return i, O, m, np.exp(p)
def rows(i, o):
    F, f = T.feat(i, o); y = CL[i].reindex(f).where(OPEN[i].reindex(f)).values-F.base.values
    return F.assign(i=i, o=o, y=y)
def xgb_all():
    """One global XGBoost per origin, trained only on targets that end before the origin."""
    grid = pd.date_range('2023-02-05', END-pd.Timedelta(days=H), freq='14D')
    G = pd.concat(Parallel(n_jobs=2)(delayed(rows)(i, o) for i in RAW for o in grid if (o-CL[i].index[0]).days >= 150)); G = G[G.y.notna()]
    c = ['h', 'dow', 'doy', 'cal', 'te', 'lag', 'tr']; out = {}
    for O in ORI+[END]:
        g = G[G.o <= O-pd.Timedelta(days=H)]
        m = XGBRegressor(n_estimators=350, max_depth=5, learning_rate=.05, subsample=.8, colsample_bytree=.8, min_child_weight=10, objective='reg:absoluteerror', n_jobs=2, random_state=1).fit(g[c], g.y)
        for i in RAW:
            if usable(i, O): F, f = T.feat(i, O); out[i, O] = np.exp(m.predict(F[c])+F.base.values)
        print('xgb', O.date(), len(g), flush=True)
    return out
if __name__ == '__main__':
    from ts_stations import one, xgb_all  # importable by the worker processes
    t = time.time(); D = CACHE/'st'; D.mkdir(exist_ok=True)
    for O in ORI+[END]:
        p = D/f'{O.date()}.pkl'
        if p.exists(): continue
        R = Parallel(n_jobs=2)(delayed(one)(i, O) for i in RAW if usable(i, O)); pickle.dump(R, open(p, 'wb')); print(O.date(), len(R), round(time.time()-t), flush=True)
    if not (D/'xgb.pkl').exists(): pickle.dump(xgb_all(), open(D/'xgb.pkl', 'wb'))
    from ts_stations import refit
    if not (D/'refit.pkl').exists():
        bad = [(i, O, m) for O in ORI+[END] for i, _, _, r in pickle.load(open(D/f'{O.date()}.pkl', 'rb')) for m in ('SARIMA', 'Armónica + ARMA') if diverged(i, O, r[m])]
        pickle.dump(Parallel(n_jobs=2)(delayed(refit)(*b) for b in bad), open(D/'refit.pkl', 'wb')); print('refit', len(bad), flush=True)
    print('fin', round(time.time()-t))
