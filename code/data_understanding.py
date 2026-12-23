"""CRISP-DM phases 2 and 3 in numbers -> results/data_understanding.txt"""
from explanatory_model import *
C, I, E, A, SH = pickle.load(open(CACHE/'cns.pkl', 'rb')); ye = np.where(O, np.exp(np.nan_to_num(Y)), np.nan); CAL = KI >= 0
raw = pd.read_csv(DATA/'ridership_2022-01_2026-09.csv.gz'); print('raw', raw.shape, {c: raw[c].nunique() for c in raw.columns[:6]})
print('grid', n*T, 'open', int(O.sum()), 'not open', int((~O).sum()), 'pct', round(100*(~O).mean(), 1))
ev = []
for i in range(n):
    d = np.diff(np.r_[0, (~O[i]).astype(int), 0]); ev += [(i, a, b-a) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
L = np.array([e[2] for e in ev]); print('closure spells', len(L), '1 day', (L == 1).sum(), '2-7', ((L > 1) & (L <= 7)).sum(), '8-60', ((L > 7) & (L <= 60)).sum(), '>60', (L > 60).sum(), 'days >60', L[L > 60].sum(), 'days <=60', L[L <= 60].sum(), 'series with a short closure', len({e[0] for e in ev if e[2] <= 60}))
tot = np.nansum(ye, 0); no = ~CAL; wd = np.array([np.mean(tot[no & (DOW == d)]) for d in range(7)])/1e6; print('network mean M by weekday', wd.round(2), 'all', (tot.mean()/1e6).round(2))
sr = np.array([np.nanmean(ye[i, no & (DOW == 6)])/np.nanmean(ye[i, no & (DOW < 5)]) for i in range(n)]); print('Sunday/weekday p10 50 90', np.percentile(sr, [10, 50, 90]).round(2), 'min', NAMES[sr.argmin()], sr.min().round(2), 'max', NAMES[sr.argmax()], sr.max().round(2))
dev = np.array([tot[t]/np.median([tot[u] for u in range(t-7, t-36, -7)])-1 if t >= 35 else np.nan for t in range(T)]); o = np.argsort(-np.abs(np.nan_to_num(dev))); of = np.array([k >= 0 and KS[k].startswith('off_') for k in KI]); big = np.abs(np.nan_to_num(dev)) > .2
print('days beyond 20%', int(big.sum()), 'calendar', int((CAL & big).sum()), 'statutory', int((of & big).sum()), 'top 50 calendar', int(CAL[o[:50]].sum()), 'statutory', int(of[o[:50]].sum()), '| calendar days', int(CAL.sum()), 'statutory', int(of.sum()))
print('noncalendar big', [(str(IDX[t].date()), round(100*dev[t])) for t in np.where(big & ~CAL)[0]][:15])
r = Y-C['nivel']-C['semana']; md = lambda q: round(100*(np.exp(np.nanmedian(np.abs(q)))-1), 1); print('median abs deviation % ordinary', md(r[:, no]), 'calendar', md(r[:, CAL]))
pickle.dump((tot, dev, CAL, sr), open(CACHE/'eda_article.pkl', 'wb'))
