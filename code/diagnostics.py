"""Diagnostic tests of the City-Network-Station model: linearity, collinearity, dependence, homoscedasticity,
correlation, noise, normality, stationarity and stability. With 315,000 observations almost every test rejects,
so each one is reported with an effect size and with the share of stations in which it fails."""
import warnings, logging
from explanatory_model import *
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, het_white, acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller, kpss, acf
C, I, E, A, _ = pickle.load(open(CACHE/'cns.pkl', 'rb')); m = np.isfinite(E); K = list(C); F = Y-E; mw = lambda P: np.where(m, P, np.nan)-np.nanmean(np.where(m, P, np.nan), axis=1, keepdims=True)
def series(i): return E[i][m[i]], np.where(m[i])[0]
if __name__ == "__main__":
    warnings.simplefilter("ignore")
    W = {k: mw(C[k])[m] for k in K}; y = mw(Y)[m]; e = E[m]; ep = (E+C['pulso_red']+C['pulso_linea'])[m]; fh = mw(F)[m]; N = len(e); st = np.repeat(np.arange(n), T).reshape(n, T)[m]; day = np.tile(np.arange(T), (n, 1))[m]
    r2 = lambda X, v: 1-np.sum((v-X@np.linalg.lstsq(X, v, rcond=None)[0])**2)/np.sum((v-v.mean())**2)
    print('N', N, 'media residuo', round(e.mean(), 4), 'sd', round(e.std(), 3), 'MAD-sd', round(1.4826*np.median(np.abs(e-np.median(e))), 3))
    print('\n# LINEALIDAD'); X1 = np.column_stack([np.ones(N), fh]); X2 = np.column_stack([X1, fh**2, fh**3]); a, b = r2(X1, y), r2(X2, y); fst = (b-a)/2/((1-b)/(N-4)); print('RESET F', round(fst, 1), 'R2', round(a, 4), '->', round(b, 4), 'pendiente', round(np.linalg.lstsq(X1, y, rcond=None)[0][1], 3))
    bad = [0, 0]
    for i in range(n):
        u, q = series(i); f = F[i][q]-F[i][q].mean(); v = Y[i][q]-Y[i][q].mean(); Z = np.column_stack([np.ones(len(u)), f]); a_, b_ = r2(Z, v), r2(np.column_stack([Z, f**2, f**3]), v); p = stats.f.sf((b_-a_)/2/((1-b_)/(len(u)-4)), 2, len(u)-4); bad[0] += p < .05; bad[1] += (b_-a_) > .01
    print('RESET por estación: falla', bad[0], 'mejora de R2 > 0.01 en', bad[1])
    lam = [stats.boxcox_llf(l, np.exp(Y[i][m[i]])/np.exp(F[i][m[i]])) for l in (0,) for i in range(1)]
    # Box-Cox: qué potencia estabiliza la relación entre desviación y nivel (Taylor)
    lv, sd = np.array([np.exp(np.nanmean(Y[i])) for i in range(n)]), np.array([np.nanmedian(np.abs(np.exp(Y[i][m[i]])-np.exp(F[i][m[i]])))*1.4826 for i in range(n)]); sl = stats.linregress(np.log(lv), np.log(sd)); print('pendiente log(sd) ~ log(nivel)', round(sl.slope, 2), '+-', round(1.96*sl.stderr, 2), 'potencia Box-Cox sugerida', round(1-sl.slope, 2))
    cal = KI[day] >= 0; we = DOW[day] >= 5; s_, c_ = W['semana'], C['calendario'][m]; Zt = np.column_stack([np.ones(cal.sum()), s_[cal]*c_[cal]]); print('no aditividad de Tukey (semana x calendario): coef', np.linalg.lstsq(Zt, ep[cal], rcond=None)[0][1].round(2), 'R2 del residuo', round(r2(Zt, ep[cal]), 3))
    for k in ('off_12Navidad', 'off_01Año Nuevo', 'off_05Día del Trabajo', 'off_09Día de la Independencia', 'xmas_eve', 'nye', 'all_souls', 'mothers_day', 'guadalupe', 'jan2', 'year_end'):
        j = KI[day] == KS.index(k); print('  ', k, {('fin de semana' if w else 'entre semana'): (round(100*(np.exp(np.median(ep[j & (we == w)]))-1), 1), sorted({f'{IDX[t]:%Y-%a}' for t in np.unique(day[j & (we == w)])})) for w in (False, True) if (j & (we == w)).any()})
    print('\n# COLINEALIDAD'); M = np.column_stack([W[k] for k in K]); R = np.corrcoef(M.T); V = np.diag(np.linalg.inv(R)); print('VIF', dict(zip(K, V.round(2)))); print('número de condición', round(np.linalg.cond(M/M.std(0)), 2)); print(pd.DataFrame(R, K, K).round(2).to_string()); print('corr con residuo', {k: round(np.corrcoef(W[k], e)[0, 1], 3) for k in K})
    Q = np.column_stack([SP[:, 1:], DW[:, 1:], H8]+[(KI == j).astype(float) for j in range(len(KS)) if (KI == j).sum() > 1]); Q = Q[:, Q.std(0) > 0]; vq = np.diag(np.linalg.inv(np.corrcoef(Q.T))); nm = ['nivel']*(SP.shape[1]-1)+['semana']*6+['temporada']*16+['calendario']*100; print('VIF columnas de diseño', {g: (round(vq[[a == g for a in nm[:len(vq)]]].max(), 2)) for g in ('nivel', 'semana', 'temporada', 'calendario')})
    for kn in (90, 120, 182, 365):
        kk = np.arange(0, T+kn, kn); S_ = np.maximum(0, 1-np.abs(tt[:, None]-kk[None])/kn)[:, 1:]; Q = np.column_stack([S_, H8]); Q = Q[:, Q.std(0) > 0]; print('  nudos cada', kn, 'VIF máximo', round(np.diag(np.linalg.inv(np.corrcoef(Q.T))).max(), 1))
    print('\n# DEPENDENCIA'); D = []
    for i in range(n):
        u, q = series(i); u = np.clip(u, -4*u.std(), 4*u.std()); g = pd.Series(np.nan, index=range(T)); g[q] = u; r1 = g.corr(g.shift(1)); r7 = g.corr(g.shift(7)); lb = acorr_ljungbox(u, [14]).lb_pvalue.iloc[0]
        X = np.column_stack([np.ones(len(u)), F[i][q]]); bp = het_breuschpagan(u, X)[1]; wh = het_white(u, X)[1]; bpg = het_breuschpagan(u, np.column_stack([np.ones(len(u)), KI[q] >= 0, DOW[q] >= 5]))[1]
        ar = np.linalg.lstsq(np.column_stack([g.shift(1), g.shift(7)])[g.notna() & g.shift(1).notna() & g.shift(7).notna()], g[g.notna() & g.shift(1).notna() & g.shift(7).notna()], rcond=None)[0]; h = (g-ar[0]*g.shift(1)-ar[1]*g.shift(7)).dropna(); lb2 = acorr_ljungbox(h, [14]).lb_pvalue.iloc[0]
        D.append(dict(dw=durbin_watson(u), r1=r1, r7=r7, lb=lb, bp=bp, white=wh, bpg=bpg, jb=stats.jarque_bera(E[i][q])[1], sk=stats.skew(E[i][q]), ku=stats.kurtosis(E[i][q]), sw=stats.shapiro(np.random.default_rng(i).choice(E[i][q], 400, replace=False))[1], adf=adfuller(u, maxlag=14)[1], kpss=kpss(u, nlags='auto')[1], arch=het_arch(u, 7)[1], out=np.mean(np.abs(E[i][q]) > 3*1.4826*np.median(np.abs(E[i][q]))), lb2=lb2, r1b=h.autocorr(1), phi1=ar[0], phi7=ar[1], sd=E[i][q].std(), rs=1.4826*np.median(np.abs(E[i][q]))))
    D = pd.DataFrame(D); print(D.median().round(3).to_string()); print('fallan (p<.05)', {k: int((D[k] < .05).sum()) for k in ('lb', 'lb2', 'bp', 'white', 'bpg', 'jb', 'sw', 'arch', 'kpss')}, 'ADF no rechaza', int((D.adf > .05).sum()), 'DW fuera de 1.5-2.5', int(((D.dw < 1.5) | (D.dw > 2.5)).sum()), '|r1|>.3', int((D.r1.abs() > .3).sum()))
    print('\n# CORRELACION ENTRE ESTACIONES'); G = pd.DataFrame(np.where(m, np.clip(E, -.5, .5), np.nan).T); P = G.corr(min_periods=200).values; iu = np.triu_indices(n, 1); cnt = m.astype(float)@m.T.astype(float); ok = np.isfinite(P[iu]); print('corr media', round(np.nanmean(P[iu]), 4), 'media |corr|', round(np.nanmean(np.abs(P[iu])), 3), 'CD Pesaran', round(np.nansum(np.sqrt(cnt[iu][ok])*P[iu][ok])*np.sqrt(2/(n*(n-1))), 1)); same = LINE[iu[0]] == LINE[iu[1]]; adj = np.array([b in ADJ[a] for a, b in zip(*iu)]); print('misma línea', round(np.nanmean(P[iu][same]), 3), 'contiguas', round(np.nanmean(P[iu][adj]), 3), 'otras líneas', round(np.nanmean(P[iu][~same]), 3))
    stt = [(s['n']) for s in B['st']]; tr = np.array([stt[a] == stt[b] for a, b in zip(*iu)]); print('mismo transbordo', round(np.nanmean(P[iu][tr]), 3)); top = np.argsort(-np.nan_to_num(P[iu]))[:8]; print([(NAMES[iu[0][t]], NAMES[iu[1][t]], round(P[iu][t], 2)) for t in top])
    print('\n# HOMOCEDASTICIDAD'); g = lambda q: round(1.4826*np.median(np.abs(e[q]-np.median(e[q]))), 3); print('dispersión: ordinarios', g(~cal), 'calendario', g(cal), 'entre semana', g(~cal & ~we), 'fin de semana', g(~cal & we)); print('entre estaciones p5/p50/p95', D.rs.quantile([.05, .5, .95]).round(3).tolist(), 'Levene p', stats.levene(*[series(i)[0] for i in range(n)])[1]); qn = pd.qcut(F[m], 5, labels=False); print('por quintil de nivel', [g(qn == k) for k in range(5)])
    print('\n# RUIDO'); sp = []; 
    for i in range(n):
        g_ = pd.Series(np.nan, index=range(T)); u, q = series(i); g_[q] = np.clip(u, -4*u.std(), 4*u.std()); x = g_.fillna(0).values; p = np.abs(np.fft.rfft(x-x.mean()))[1:]**2; p = p[:860].reshape(-1, 10).mean(1); sp.append(p/p.mean())
    sp = np.median(sp, 0); print('planitud espectral', round(np.exp(np.mean(np.log(sp)))/np.mean(sp), 3), 'potencia por periodo: >90 d', round(sp[:2].mean(), 2), '15-90 d', round(sp[2:11].mean(), 2), '7 d', round(sp[23:26].max(), 2), '2-3 d', round(sp[-28:].mean(), 2)); print('señal/ruido (var)', round(np.var(fh)/np.var(e), 1))
    AC = np.nanmedian([acf(series(i)[0].clip(-.5, .5), nlags=28) for i in range(n)], 0); print('ACF mediana', AC.round(3).tolist())
    a, U, S, z, om, kq = pickle.load(open(CACHE/'cns_dyn.pkl', 'rb')); m2 = np.isfinite(z); R2 = []
    for i in range(n):
        q_ = np.where(m2[i])[0]; v = np.clip(z[i][q_], -5, 5); g_ = pd.Series(np.nan, index=range(T)); g_[q_] = v; X = np.column_stack([np.ones(len(v)), F[i][q_]])
        R2.append(dict(dw=durbin_watson(v), r1=g_.corr(g_.shift(1)), r7=g_.corr(g_.shift(7)), lb=acorr_ljungbox(v, [14]).lb_pvalue.iloc[0], bp=het_breuschpagan(v, np.column_stack([np.ones(len(v)), DOW[q_] >= 5]))[1], bp0=het_breuschpagan(np.clip(E[i][q_], -4*E[i][q_].std(), 4*E[i][q_].std()), np.column_stack([np.ones(len(v)), DOW[q_] >= 5]))[1]))
    R2 = pd.DataFrame(R2); print('\n# DESPUES DE LA DINAMICA'); print(R2.median().round(3).to_dict(), 'fallan', {k: int((R2[k] < .05).sum()) for k in ('lb', 'bp', 'bp0')}, 'DW fuera', int(((R2.dw < 1.5) | (R2.dw > 2.5)).sum())); zz = z[m2]; mm_ = lambda s_: round(1.4826*np.median(np.abs(z[m2 & s_])), 2); w_ = np.broadcast_to(DOW >= 5, z.shape); print('dispersión entre semana', mm_(~w_), 'fin de semana', mm_(w_), 'calendario', mm_(np.broadcast_to(KI >= 0, z.shape)), 'quintiles', [round(1.4826*np.median(np.abs(z[m][qn == k])), 2) for k in range(5)]); DIS2 = [['Entre semana', mm_(~w_)], ['Fin de semana', mm_(w_)]]; nu = stats.t.fit(np.random.default_rng(0).choice(zz, 60000), floc=0); print('t de Student', np.round(nu, 2)); AC2 = np.nanmedian([acf(np.clip(z[i][m2[i]], -5, 5), nlags=28) for i in range(n)], 0); print('ACF', AC2.round(3)[:9])
    # estabilidad: dos mitades y navaja por semanas
    iC, iP = NAMES.index(('3', 'Copilco')), NAMES.index(('5', 'Politécnico')); h1 = np.arange(T) < T//2; near = lagged(); _, I1 = fit(O & h1, near, pulses=False); _, I2 = fit(O & ~h1, near, pulses=False); a = np.array([I1['calendario'][k] for k in KS]); b = np.array([I2['calendario'][k] for k in KS]); ok = (a != 0) & (b != 0); print('\n# ESTABILIDAD corr efectos calendario mitades', round(np.corrcoef(a[ok], b[ok])[0, 1], 3), 'dif media abs', round(100*np.mean(np.abs(np.exp(a[ok])-np.exp(b[ok]))), 1), 'vecinas', round(100*(np.exp(I1['vec_red'])-1), 1), round(100*(np.exp(I2['vec_red'])-1), 1), 'fechas', ok.sum())
    G_ = 40; blk = np.random.default_rng(3).permutation(T//7+1)[np.arange(T)//7]%G_; J = []
    for k in range(G_):
        _, z = fit(O & (blk != k), near, it=5, pulses=False); J.append(np.r_[z['vec_red'], z['vecinas'][31], z['parcial'], z['esc_red'], z['escuelas'][iC, 1], z['escuelas'][iP, 2], [z['calendario'][q] for q in KS]])
    J = np.array(J); se = np.sqrt((G_-1)/G_*((J-J.mean(0))**2).sum(0)); full = np.r_[I['vec_red'], I['vecinas'][31], I['parcial'], I['esc_red'], I['escuelas'][iC, 1], I['escuelas'][iP, 2], [I['calendario'][q] for q in KS]]; lab = ['vecina (red)', 'vecina Allende', 'parcial', 'SEP', 'UNAM', 'IPN', 'UNAM Copilco', 'IPN Politécnico']+KS
    CIx = pd.DataFrame({'efecto': 100*(np.exp(full)-1), 'lo': 100*(np.exp(full-1.96*se)-1), 'hi': 100*(np.exp(full+1.96*se)-1)}, index=lab).round(1); print(CIx.to_string())
    pickle.dump(dict(D=D, R=R, V=V, AC=AC, sp=sp, CI=CIx, P=P), open(CACHE/'diag.pkl', 'wb'))
    # salida para el visor
    qs = np.linspace(.0005, .9995, 120); z = (e-np.median(e))/(1.4826*np.median(np.abs(e-np.median(e)))); dc = pd.qcut(fh, 40, labels=False)
    J = dict(k=K, vif=V.round(2).tolist(), R=R.round(2).tolist(), acf=np.round(AC, 3).tolist(), sp=np.round(sp, 2).tolist(), qq=[stats.norm.ppf(qs).round(2).tolist(), np.quantile(z, qs).round(2).tolist()],
             lin=[[round(float(100*(np.exp(np.median(fh[dc == k]))-1)), 1), round(float(100*(np.exp(np.median(y[dc == k]))-1)), 1)] for k in range(40)],
             dis=[['Entre semana', g(~cal & ~we)], ['Fin de semana', g(~cal & we)], ['Fecha del calendario', g(cal)]], q5=[g(qn == k) for k in range(5)],
             acf2=np.round(AC2, 3).tolist(), nu=round(float(nu[0]), 2), qt=[stats.t.ppf(qs, nu[0], 0, nu[2]).round(2).tolist(), np.quantile(zz, qs).round(2).tolist()], dis2=DIS2, rs=np.round(D.rs, 3).tolist(), dw=np.round(D.dw, 2).tolist(), r1=np.round(D.r1, 2).tolist(), ci={k: v for k, v in zip(CIx.index, CIx.values.tolist())})
    json.dump(J, open(ROOT/'visor'/'diag.json', 'w'), ensure_ascii=False, separators=(',', ':'))
    pc = lambda v: np.round(100*(np.exp(np.percentile(v, [5, 50, 95]))-1), 1); s7 = np.array([[C['semana'][i][np.where(DOW == d)[0][0]] for d in range(7)] for i in range(n)])
    print('\nRANGOS nivel', np.percentile(np.exp(np.nanmean(np.where(m, C['nivel'], np.nan), 1)), [5, 50, 95]).round(), 'semana', (100*(np.exp(np.median(s7, 0))-1)).round(1), 'temporada', (100*(np.exp(np.median(C['temporada'][:, :365], 0))-1)).min().round(1), (100*(np.exp(np.median(C['temporada'][:, :365], 0))-1)).max().round(1), 'calendario', pc(C['calendario'][m & (KI >= 0)[None]]), 'red', pc(C['pulso_red'][m]), 'linea', pc(C['pulso_linea'][m]), 'residuo<10%', np.mean(np.abs(np.exp(e)-1) < .1).round(3), 'parcial', int(((C['parcial'] != 0) & m).sum()), 'vecinas', int(((C['vecinas'] != 0) & m).sum()), int((np.array(I['dias']) > 0).sum()), 'tipos', len(KS))
