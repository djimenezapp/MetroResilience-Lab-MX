"""Causes, prevention and Zócalo-Allende substitution for the viewer -> visor/causas.json
Inputs in data/tt2026-b125/ are result tables of the degree project 2026-B125 (ESCOM-IPN)."""
from common import *
import json
T=DATA/'tt2026-b125'; rd=lambda n:pd.read_csv(T/n,encoding='utf-8-sig'); J={}; L=lambda s:s.replace('linea ','').upper()
t=rd('tipo_de_causa_por_linea.csv'); J['tipo']={L(r.linea):[int(r['Cíclica']),int(r['Programada']),int(r['Esporádica']),int(r['Falsa alarma'])] for _,r in t.iterrows()}
c=rd('causas_ciclicas_programadas_esporadicas.csv'); J['cau']=[[r.causa,r.tipo_causa,int(r.registros),str(r.meses_mas_frecuentes),float(r.pct_en_3_meses)] for _,r in c.iterrows()]
e=rd('efecto_por_causa.csv'); f=lambda v:None if pd.isna(v) else round(float(v),1); J['ef']=[[r.causa,int(r.registros),f(r.pct_caidas),f(r.cambio_mediano_en_caidas_pct),f(r.pasajeros_medianos_en_caidas),f(r.cambio_mediano_en_alzas_pct),f(r.pasajeros_medianos_en_alzas),int(r.caidas),int(r.alzas)] for _,r in e.iterrows()]
l=rd('lineas_conflictivas.csv'); J['lin']=[[L(r.linea),round(r.pasajeros_afectados_por_estacion),round(float(r.dias_criticos_por_estacion),1),float(r.pct_caidas),float(r.pct_falsa_alarma_osint),r.causa_principal_osint] for _,r in l.iterrows()]
s=rd('estaciones_conflictivas.csv').head(10); J['est']=[[L(r.linea),r.estacion,int(r.dias_criticos),round(r.pasajeros_afectados),float(r.pct_caidas)] for _,r in s.iterrows()]
r=rd('fechas_recurrentes.csv').head(9); J['rec']=[[q.mes_dia,int(q.estaciones),int(q.anios)] for _,q in r.iterrows()]
M=pd.read_pickle(CACHE/'mad.pkl'); g=lambda l,s:M[(M.linea==l)&(M.estacion==s)].set_index('fecha')
z=g('linea 2','zócalo/tenochtitlan'); a=g('linea 2','allende'); d=pd.DataFrame({'z':100*(z.afluencia/z.med-1),'zc':z.closed.astype(bool),'a':100*(a.afluencia/a.med-1),'ac':a.closed.astype(bool)}); d=d.replace([np.inf,-np.inf],np.nan); d.loc[d.zc,'z']=-100; d=d[~d.ac&d.a.notna()&d.z.notna()]
J['za']=[[str(i.date()),round(q.z),round(q.a),int(q.zc)] for i,q in d.iterrows() if q.z<=-30 or q.a>=30]
S=lambda m:[int(m.sum()),round(float(d.a[m].median()),1),round(100*float((d.a[m]>20).mean()))]
J['zs']=dict(cer=S(d.zc),baj=S((~d.zc)&(d.z<=-40)),nor=S((~d.zc)&(d.z.abs()<=15)))
# 7-day median against same-weekday median, Pantitlán (Line 1), around Holy Week 2026
p=g('linea 1','pantitlán'); y=p.afluencia.where(~p.closed.astype(bool)); m7=y.rolling(7,min_periods=4).median().shift(1); w=slice('2026-03-02','2026-05-10')
J['mad']=dict(d0='2026-03-02',y=[int(v) for v in y[w].fillna(0)],m7=[int(v) for v in m7[w]],ms=[int(v) for v in p.med[w]])
al=pd.read_csv(DATA/'alerts_2026-08_2027-01.csv',parse_dates=['fecha']); q=al[al.fecha>='2026-10-01'].groupby('fecha').agg(n=('estacion','count'),r=('riesgo_vs_mismo_dia','median')); q=q[q.n>=12]
J['al']=[[str(i.date()),int(v.n),round(float(v.r),1),[[L(b.linea),b.estacion,round(100*b.prob_critica)] for _,b in al[al.fecha==i].sort_values('prob_critica',ascending=False).head(4).iterrows()]] for i,v in q.iterrows()]
J['val']=[[r2.estrato,int(r2.dias_en_alerta),int(r2.criticas),float(r2.tasa_critica_pct)] for _,r2 in rd('tasas_afluencia_real_por_estrato.csv').iterrows()]
json.dump(J,open(ROOT/'visor'/'causas.json','w'),ensure_ascii=False,separators=(',',':'))
if __name__=='__main__':
    for k in ('tipo','cau','ef','lin','est','rec','zs','val'): print(k,J[k])
    print(len(J['za']),[(x[0],x[1],x[2]) for x in J['al']]); print(al.shape, al.estacion.nunique()); mm=J['mad']; print(mm['y'][:40],mm['m7'][:40],mm['ms'][:40])
