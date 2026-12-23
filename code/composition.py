from evaluation import *
A=frame(END,'A'); B=frame(END,'B'); D=A.merge(B[['fecha']+KEY+['yhat','yhat_lower','yhat_upper','crit','pf']],on=['fecha']+KEY,suffixes=('','_B')); D['closed']=D.closed.astype(bool)
D['tag']=D.fecha.map(TAG).fillna('ordinary'); D['cal']=D.tag!='ordinary'; D['offi']=D.fecha.isin(off); D['dev']=D.afluencia-D.yhat; D['dev_B']=D.afluencia-D.yhat_B
D.to_parquet(CACHE/'D.parquet'); V=D[~D.closed]
print('N',len(D),'open',len(V),'days',D.fecha.nunique())
print('critA',V.crit.sum(),V.crit.sum()/len(D),V.crit.mean(),'critB',V.crit_B.sum(),V.crit_B.mean(),'both',(V.crit&V.crit_B).sum())
print('pf only',(V.pf&~V.mad_flag).mean(),'mad only',(~V.pf&V.mad_flag).mean())
print('calendar days',D[D.cal].fecha.nunique(),D[D.cal].fecha.nunique()/D.fecha.nunique(),'official',D[D.offi].fecha.nunique())
for c in ['crit','crit_B']:
    print(c,'share on cal days',V[V.cal][c].sum()/V[c].sum(),'rate cal',V[V.cal][c].mean(),'rate ord',V[~V.cal][c].mean())
print('absdev crit A cal share',V[(V.crit==1)&V.cal].dev.abs().sum()/V[V.crit==1].dev.abs().sum())
n=V.groupby('fecha').agg(n=('crit','sum'),N=('crit','size'),nB=('crit_B','sum'),cal=('cal','first'),tag=('tag','first')); n['r']=n.n/n.N; n['rB']=n.nB/n.N
print(n.sort_values('n',ascending=False).head(45).to_string())
print('B top',n.sort_values('nB',ascending=False).head(25).to_string())
for t in (.05,.1,.25): print(t,'days A',(n.r>=t).sum(),'share crit',n[n.r>=t].n.sum()/n.n.sum(),'of which cal',n[(n.r>=t)&n.cal].n.sum()/n[n.r>=t].n.sum(),'| B',(n.rB>=t).sum(),n[n.rB>=t].nB.sum()/n.nB.sum())
print('median abs rel',(V[V.crit==1].dev/V[V.crit==1].yhat).abs().median(), 'down share',(V[V.crit==1].dev<0).mean(),(V[V.crit_B==1].dev_B<0).mean())
print('mean insample r coverage A',1-V.pf.mean(),'B',1-V.pf_B.mean())
print('year',V.groupby(V.fecha.dt.year)[['crit','crit_B']].mean())
