"""Shared data preparation and causal seasonal-MAD detector."""
import pandas as pd, numpy as np
from dateutil.easter import easter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; RES=ROOT/'results'; FIG=ROOT/'figures'; CACHE=ROOT/'cache'; CACHE.mkdir(exist_ok=True); (CACHE/'fits').mkdir(exist_ok=True)
KEY=['linea','estacion']
CULT={(1,2):'jan2',(1,6):'epiphany',(2,14):'valentine',(3,8):'womens_day',(5,10):'mothers_day',(9,15):'grito',
      (11,1):'all_saints',(11,2):'all_souls',(12,12):'guadalupe',(12,24):'xmas_eve',(12,31):'nye'}
def load():
    a=pd.read_csv(DATA/'ridership_2022-01_2026-09.csv.gz',parse_dates=['fecha'])
    a['estacion']=a.estacion.replace({'gómez farias':'gómez farías'})   # one station spelled two ways in the source
    a=a.groupby(['fecha']+KEY).afluencia.sum().reset_index().sort_values(KEY+['fecha']).reset_index(drop=True)
    a['afluencia']=a.afluencia.astype(float); a['dow']=a.fecha.dt.dayofweek
    return a
def mad_detector(a,window=5,z=3.5,closure=.05):
    a=a.copy(); G=[a.linea,a.estacion,a.dow]
    mov=lambda s,f:s.groupby(G).transform(lambda x:f(x.dropna()).reindex(x.index))
    med=lambda x:x.rolling(window,min_periods=3).median().shift(1)
    ref=mov(a.afluencia.where(a.afluencia>0),med)
    a['closed']=(a.afluencia==0)|(a.afluencia<closure*ref)
    v=a.afluencia.where(~a.closed)
    a['med']=mov(v,med)
    def madf(x):
        m=x.rolling(window,min_periods=3).median().shift(1)
        return (x.shift(1)-m).abs().rolling(window,min_periods=3).median()
    a['mad']=mov(v,madf)
    a['z']=(a.afluencia-a.med)/(a['mad']*1.4826+1e-6)
    a['mad_flag']=(a.z.abs()>z)&~a.closed
    return a
def ext_holidays(y0=2022,y1=2027):
    r=[]
    for y in range(y0,y1+1):
        for (m,d),n in CULT.items(): r.append((n,pd.Timestamp(y,m,d)))
        e=pd.Timestamp(easter(y))
        for k in range(-7,8): r.append((f'easter{k:+d}',e+pd.Timedelta(days=k)))
    return pd.DataFrame(r,columns=['holiday','ds'])
