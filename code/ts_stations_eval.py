"""Findings from the 195 station forecasts: error, best algorithm, drivers, bottom-up total, surprises and outlook."""
from ts_stations import *
from scipy.stats import spearmanr
MO = ['Ingenuo semanal', 'Holt-Winters', 'SARIMA', 'Armónica + ARMA', 'Prophet, feriados', 'Prophet, fechas culturales', 'XGBoost', 'Combinación']
XG = pickle.load(open(CACHE/'st'/'xgb.pkl', 'rb')); FC = {}
RF = {(i, O, m): p for i, O, m, p in pickle.load(open(CACHE/'st'/'refit.pkl', 'rb'))}; CUT = {}
for O in ORI+[END]:
    for i, o, f, r in pickle.load(open(CACHE/'st'/f'{O.date()}.pkl', 'rb')):
        r['XGBoost'] = XG[i, O]
        for m in MO[:-1]:
            r[m] = RF.get((i, O, m), r[m])
            if diverged(i, O, r[m]): CUT.setdefault(m, []).append((i, str(O.date()))); r[m] = np.clip(np.nan_to_num(r[m], posinf=1e12), *limits(i, O))
        bad = {m for m in CUT if (i, str(O.date())) in CUT[m]}  # known before the outcome: models that hit the limit leave the combination
        r['Combinación'] = np.exp(np.mean([np.log(r[m]) for m in MO[3:7:2]+['XGBoost'] if m not in bad], 0)); FC[i, O] = r
CN = set(TAG); P = []
for (i, O), r in FC.items():
    if O == END: continue
    f = pd.date_range(O+pd.Timedelta(days=1), periods=H); f = f[f <= END]; y = RAW[i].reindex(f).where(OPEN[i].reindex(f)); n = len(f)
    P.append(pd.DataFrame({'i': i, 'O': O, 'f': f, 'h': np.arange(1, n+1), 'y': y.values, **{m: r[m][:n] for m in MO}}))
P = pd.concat(P).dropna(subset=['y']); P['c'] = P.f.isin(CN)
E = P[MO].sub(P.y, axis=0).abs().assign(i=P.i, O=P.O, y=P.y, c=P.c)
W = lambda g: 100*g[MO].sum()/g.y.sum()
if __name__ == '__main__':
    print('reajustes', pd.Series([k[2] for k in RF]).value_counts().to_dict(), 'aún fuera de rango', {m: len(v) for m, v in CUT.items()}, CUT); print('global\n', pd.DataFrame({'todo': W(E), 'ord': W(E[~E.c]), 'cal': W(E[E.c])}).round(2).to_string())
    T = pd.DataFrame({i: W(g) for i, g in E.groupby('i')}).T; print('series evaluadas', len(T), 'orígenes', E.groupby('i').O.nunique().value_counts().to_dict())
    print('mediana por estación\n', T.median().round(2).to_string()); print('gana\n', T.idxmin(axis=1).value_counts().to_string()); print('gana sin combinación\n', T[MO[:-1]].idxmin(axis=1).value_counts().to_string())
    print('rango medio\n', T.rank(axis=1).mean().round(2).to_string()); print('combinación mejor que', {m: int((T['Combinación'] < T[m]).sum()) for m in MO[:-1]})
    print('por origen\n', pd.DataFrame({str(o.date()): W(g) for o, g in E.groupby('O')}).round(1).to_string())
    st = pd.DataFrame(B['st']); c = T['Combinación']; print(c.describe().round(2).to_string(), 'menos de 10%', (c < 10).sum(), 'más de 15%', (c > 15).sum())
    x = pd.DataFrame({'e': c, 'm': st.m, 'o': st.o, 'n': st.n, 'l': st.l}); x['d'] = np.hypot((st.x+99.1332)*104.98, (st.y-19.4326)*110.57)
    x['w'] = [RAW[i][OPEN[i]].pipe(lambda s: s[s.index.dayofweek > 4].mean()/s[s.index.dayofweek < 5].mean()) for i in range(195)]
    x['we'] = (x.w-x.w.median()).abs(); x['cb'] = P.assign(e=np.log(P.y/P['Combinación'])).groupby(['i', 'O']).e.median().abs().groupby('i').mean()
    for k in ('m', 'o', 'd', 'w', 'cb'): print('spearman', k, [round(float(v), 4) for v in spearmanr(x.e, x[k], nan_policy='omit')])
    print(x.sort_values('e').head(12).round(2).to_string()); print(x.sort_values('e').tail(20).round(2).to_string()); print(x.groupby('l').e.median().round(1).to_dict())
    z = pd.Series({i: int((~OPEN[i]).sum()) for i in RAW}); x['z'] = z; x['g'] = np.where(x.l == '12', 'L12', np.where(z >= 60, 'cierre', 'sin cierre')); print(x.groupby('g').e.agg(['median', 'size']).round(2)); print('spearman m sin cierre', spearmanr(x.e[z < 60], x.m[z < 60]))
    print('ganador y tamaño', x.assign(b=T[MO[:-1]].idxmin(axis=1)).groupby('b')[['m', 'e', 'z', 'w', 'o']].median().round(2).to_string())
    # de abajo hacia arriba: suma de estaciones contra el pronóstico directo de la red
    R0 = pickle.load(open(CACHE/'ts_forecasts.pkl', 'rb')); net = {(k, O): r for k, O, f, r in R0}; e = [0, 0, 0]
    for O in ORI:
        f = pd.date_range(O+pd.Timedelta(days=1), periods=H); f = f[f <= END]; q = np.zeros(len(f)); y = sum(RAW[i].reindex(f).fillna(0).values for i in RAW)
        for i in RAW:
            q += FC[i, O]['Combinación'][:len(f)] if (i, O) in FC else RAW[i][:O].iloc[-28:].mean()
        d = net['red', O]['Combinación'][:len(f)]; e[0] += abs(q-y).sum(); e[1] += abs(d-y).sum(); e[2] += y.sum(); print(O.date(), 'suma', round(100*abs(q-y).sum()/y.sum(), 2), 'directo', round(100*abs(d-y).sum()/y.sum(), 2))
    q4 = lambda k: S0[k]; rr = net['red', END]['Combinación']; f = pd.date_range(END+pd.Timedelta(days=1), periods=H); tot = sum(RAW[i] for i in RAW); print('red 4T', round(rr.mean()), 'suma', round(sum(FC[i, END]['Combinación'] for i in RAW if (i, END) in FC).mean()), 'mismo periodo 2025', round(tot.reindex(f-pd.Timedelta(days=364)).mean()), '3T26 vs 3T25', round(100*(tot['2026-07-01':'2026-09-30'].mean()/tot['2025-07-02':'2025-10-01'].mean()-1), 1))
    print('suma', round(100*e[0]/e[2], 2), 'directo', round(100*e[1]/e[2], 2))
    # sorpresas: diferencia mediana de nivel en cada trimestre
    s = P.assign(r=np.log(P.y/P['Combinación'])).groupby(['i', 'O']).agg(r=('r', 'median'), n=('r', 'size')).reset_index(); s['pc'] = 100*(np.exp(s.r)-1); s['net'] = s.groupby('O').pc.transform('median')
    s['est'] = st.n[s.i].values; s['l'] = st.l[s.i].values
    print(s.groupby('O').pc.describe().round(1).to_string()); print(s[s.n >= 45].assign(a=lambda d: d.pc.abs()).sort_values('a', ascending=False).head(40).round(1).to_string())
    s.to_pickle(CACHE/'st_surprise.pkl')
    # intervalos conformes secuenciales al 90%
    P['r'] = np.log(P.y/P['Combinación']).abs(); P['b'] = np.digitize(P.h, [8, 31]); cov = []
    for O in ORI[3:]:
        q = P[P.O < O].groupby(['i', 'b']).r.quantile(.9); t = P[P.O == O]; cov.append(pd.DataFrame({'c': t.c, 'k': t.r.values <= q.reindex(pd.MultiIndex.from_arrays([t.i, t.b])).values}))
    cov = pd.concat(cov); print('cobertura', round(100*cov.k.mean(), 1), (100*cov.groupby('c').k.mean()).round(1).to_dict())
    Q = P.groupby(['i', 'b']).r.quantile(.9); f = pd.date_range(END+pd.Timedelta(days=1), periods=H); J = {'m': MO, 's': [], 'cov': round(100*cov.k.mean(), 1), 'covc': round(100*cov[cov.c].k.mean(), 1), 'n': len(T)}
    for i in RAW:
        if i not in T.index or (i, END) not in FC: J['s'].append({'e': T.loc[i].round(1).tolist()} if i in T.index else None); continue
        p = FC[i, END]['Combinación']; b = f-pd.Timedelta(days=364); o = OPEN[i].reindex(b).values; y0 = RAW[i].reindex(b).values
        g = E[E.i == i]; J['s'].append(dict(e=T.loc[i].round(1).tolist(), o=round(float(W(g[~g.c])['Combinación']), 1), c=round(float(W(g[g.c])['Combinación']), 1), n=int(g.O.nunique()), p=p.round().astype(int).tolist(), q=[round(float(Q.get((i, k), np.nan)), 3) for k in range(3)], g=round(100*(p[o].sum()/y0[o].sum()-1), 1) if o.mean() > .8 else None))
    json.dump(J, open(CACHE/'pron_base.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    g = pd.Series({i: v['g'] for i, v in enumerate(J['s']) if v and v.get('g') is not None}); print('sin pronóstico', [NAMES[i] for i, v in enumerate(J['s']) if not v or 'p' not in v]); print(g.describe().round(1).to_string())
    print([(NAMES[i], round(v, 1), J['s'][i]['q'][2]) for i, v in g.sort_values().items()][:12]); print([(NAMES[i], round(v, 1), J['s'][i]['q'][2]) for i, v in g.sort_values().items()][-14:])
    # datos del visor y pronóstico congelado para compararlo con lo que se publique después
    wk = lambda v: [None if np.isnan(a).sum() > 3 else round(float(np.nanmean(a))) for a in np.array_split(np.asarray(v, float), len(v)//7)]
    s3 = s[(s.O == ORI[-1]) & (s.n >= 45)].set_index('i').pc
    for i, v in enumerate(J['s']):
        y = RAW[i].where(OPEN[i]).iloc[-182:].values; q = np.array(v['q'])[np.digitize(np.arange(1, 85), [8, 31])]; p = np.array(v['p'][:84])
        v.update(w=wk(y), f=wk(p), lo=wk(p*np.exp(-q)), hi=wk(p*np.exp(q)), s=round(float(s3[i]), 1) if i in s3 else None)
    J['w'] = {'med': T.median().round(1).tolist(), 'cal': W(E[E.c]).round(1).tolist(), 'win': [int((T.idxmin(axis=1) == m).sum()) for m in MO], 'win1': [int((T[MO[:-1]].idxmin(axis=1) == m).sum()) for m in MO[:-1]]}
    json.dump(J, open(ROOT/'visor'/'pron.json', 'w'), ensure_ascii=False, separators=(',', ':')); RES.mkdir(exist_ok=True)
    k = np.digitize(np.arange(1, H+1), [8, 31])
    pd.concat([pd.DataFrame({'date': f.date, 'line': NAMES[i][0], 'station': NAMES[i][1], 'forecast': v['p'], 'low90': (np.array(v['p'])*np.exp(-np.array(v['q'])[k])).round().astype(int), 'high90': (np.array(v['p'])*np.exp(np.array(v['q'])[k])).round().astype(int)}) for i, v in enumerate(J['s'])]).to_csv(ROOT/'data'/'frozen_station_forecast_2026-10_12.csv.gz', index=False)
    T.round(2).assign(line=[NAMES[i][0] for i in T.index], station=[NAMES[i][1] for i in T.index]).set_index(['line', 'station']).to_csv(ROOT/'results'/'station_forecast_error.csv')
    out = [i for i, v in enumerate(J['s']) if v['g'] is not None and abs(np.log(1+v['g']/100)) > v['q'][2]]; print('fuera del margen', [(NAMES[i], J['s'][i]['g']) for i in out])
