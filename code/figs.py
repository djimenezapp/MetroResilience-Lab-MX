import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from evaluation import TAG,CACHE,RES,FIG
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','xtick.color':'#52514e','ytick.color':'#52514e','axes.labelcolor':'#0b0b0b','grid.color':'#e1e0d9','grid.linewidth':.6,'savefig.dpi':300,'savefig.bbox':'tight'})
C1,C2,C3='#2a78d6','#eb6834','#1baf7a'; G='#898781'
# Fig 1 design
f,a=plt.subplots(figsize=(7.4,3.5)); a.set_xlim(0,100); a.set_ylim(0,50); a.axis('off')
def bx(x,y,w,h,t,s,c='#f3f2ee'):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=c,ec='#8a8984',lw=.8)); a.text(x+w/2,y+h-3.6,t,ha='center',va='center',weight='bold',fontsize=8.6); a.text(x+w/2,y+(h-5.5)/2,s,ha='center',va='center',fontsize=7.7,color='#3d3c39',linespacing=1.35)
bx(0,14,20,22,'Open daily data','195 line–station series\n338,130 station-days\nJan 2022 – Sep 2026')
bx(27,28,22,20,'Calendar A','official holidays\n(7 statutory dates)','#dceafa'); bx(27,2,22,20,'Calendar B','A + Easter fortnight\n+ 11 cultural dates','#fde5da')
bx(56,14,19,22,'Consensus label','outside Prophet 95%\nband AND robust\nweekday |z| > 3.5')
bx(82,33,18,15,'RQ1','what the anomalies\nare made of'); bx(82,17.5,18,15,'RQ2','rolling-origin skill,\n1–6 months ahead'); bx(82,2,18,15,'RQ3','prospective test,\nAug–Sep 2026')
for p,q in (((20,27),(27,38)),((20,23),(27,12)),((49,38),(56,28)),((49,12),(56,22)),((75,28),(82,40.5)),((75,25),(82,25)),((75,22),(82,9.5))): a.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color='#6d6c68',lw=.9,shrinkA=1,shrinkB=1))
f.savefig(FIG/'Figure_1.png'); plt.close(f)
# Fig 2 timeline
D=pd.read_parquet(CACHE/'D.parquet'); V=D[~D.closed]; n=V.groupby('fecha').agg(A=('crit','mean'),B=('crit_B','mean'),cal=('cal','first'))*[100,100,1]
f,ax=plt.subplots(2,1,figsize=(7.4,4.6),sharex=True,sharey=True)
for x,c,t in zip(ax,'AB',('(a) Detector with official holidays only (calendar A)','(b) Detector with Easter and cultural dates added (calendar B)')):
    for k,col in ((False,G),(True,C2)):
        z=n[n.cal==k]; x.vlines(z.index,0,z[c],color=col,lw=1.0 if k else .7,zorder=3 if k else 2)
    x.set_title(t,loc='left',fontsize=9,weight='bold'); x.grid(axis='y'); x.set_axisbelow(True); x.set_ylabel('Stations in critical\nanomaly (%)'); x.set_ylim(0,100)
def lab(x,d,y,t,dx): x.annotate(t,(pd.Timestamp(d),y),(dx,0),textcoords='offset points',fontsize=7.5,va='center',ha='left' if dx>0 else 'right')
for y,d,v in ((2022,'2022-04-15',82),(2023,'2023-04-07',92),(2024,'2024-03-29',93),(2025,'2025-04-18',96),(2026,'2026-04-03',94)): lab(ax[0],d,v,'Good Friday' if y==2022 else 'GF',4)
lab(ax[0],'2024-12-24',72,'24 Dec',-4); lab(ax[1],'2026-06-11',81,'World Cup\nopening',-5); lab(ax[0],'2026-06-11',79,'World Cup',4)
ax[0].legend([Line2D([],[],color=C2,lw=2),Line2D([],[],color=G,lw=2)],['Calendar day','Ordinary day'],loc='upper left',bbox_to_anchor=(0.62,1.24),ncol=2,frameon=False,fontsize=8); ax[1].xaxis.set_major_locator(md.YearLocator()); ax[1].xaxis.set_major_formatter(md.DateFormatter('%Y')); f.tight_layout(); f.savefig(FIG/'Figure_2.png'); plt.close(f)
# Fig 3 AP
T=pd.read_csv(RES/'results_metrics.csv'); M=[('station','Station rate'),('lookup','Calendar lookup'),('rf','Random forest'),('xgb_cal','XGBoost, calendar + station'),('xgb','XGBoost + Prophet')]
f,ax=plt.subplots(1,2,figsize=(7.4,2.9),sharey=True,sharex=True)
for x,v,t in zip(ax,'AB',('(a) Target from calendar A','(b) Target from calendar B')):
    for off_,s,c,mk in ((-.14,'all',C1,'o'),(.14,'ordinary',C2,'s')):
        z=T[T.set==f'{v} exante lead1 {s}'].set_index('model')
        for i,(m,_) in enumerate(M): r=z.loc[m]; x.plot([r.AP_lo,r.AP_hi],[i+off_]*2,color=c,lw=1.6,solid_capstyle='round'); x.plot(r.AP,i+off_,mk,color=c,ms=6,mec='white',mew=.8); x.text(r.AP_hi+.012,i+off_,f'{r.AP:.3f}',va='center',fontsize=7.2,color='#3d3c39')
    x.set_title(t,loc='left',fontsize=9,weight='bold'); x.grid(axis='x'); x.set_axisbelow(True); x.set_xlabel('Average precision (95% CI)'); x.set_xlim(0,.68)
ax[0].set_yticks(range(5),[b for _,b in M]); ax[0].invert_yaxis()
f.legend([Line2D([],[],color=C1,marker='o',lw=1.6),Line2D([],[],color=C2,marker='s',lw=1.6)],['All days','Ordinary days only'],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.6,1.07),fontsize=8); f.tight_layout(); f.savefig(FIG/'Figure_3.png'); plt.close(f)
# Fig 4 horizon
P=pd.read_parquet(CACHE/'preds_lead.parquet'); E=P[(P.proto=='exante')&(P.O!='2026-07-31')&P.fecha.between('2025-05-01','2026-08-31')]
f,ax=plt.subplots(1,2,figsize=(7.4,2.9)); 
for v,c in (('A',C1),('B',C2)):
    for cal,ls in ((True,'-'),(False,'--')):
        w=[];k=[]
        for l in (1,2,3): z=E[(E.v==v)&(E.lead==l)&(E.cal==cal)]; w.append(100*(z.afluencia-z.yhat).abs().sum()/z.afluencia.sum()); k.append(100*((z.afluencia>=z.yhat_lower)&(z.afluencia<=z.yhat_upper)).mean())
        for x,y in zip(ax,(w,k)): x.plot((1,2,3),y,ls,color=c,marker='o',ms=5.5,mec='white',lw=1.8)
        print(v,cal,np.round(w,1),np.round(k,1))
for x,t,yl in zip(ax,('(a) Forecast error','(b) Coverage of the 95% band'),('WAPE (%)','Observed coverage (%)')): x.set_xticks((1,2,3),['1–2','3–4','5–6']); x.set_xlabel('Forecast horizon (months)'); x.set_ylabel(yl); x.set_title(t,loc='left',fontsize=9,weight='bold'); x.grid(axis='y'); x.set_xlim(.8,3.2)
ax[0].set_ylim(0,30); ax[1].set_ylim(60,100); ax[1].axhline(95,color='#52514e',lw=.8); ax[1].text(3.18,95.6,'nominal 95%',ha='right',fontsize=7.5)
f.legend([Line2D([],[],color=C1,lw=1.8),Line2D([],[],color=C1,lw=1.8,ls='--'),Line2D([],[],color=C2,lw=1.8),Line2D([],[],color=C2,lw=1.8,ls='--')],['A, calendar days','A, ordinary days','B, calendar days','B, ordinary days'],ncol=4,loc='upper center',frameon=False,bbox_to_anchor=(.5,1.08),fontsize=8); f.tight_layout(); f.savefig(FIG/'Figure_4.png'); plt.close(f)
# Fig 5 maps
from matplotlib.colors import LinearSegmentedColormap as L
cm=L.from_list('b',['#cde2fb','#6da7ec','#2a78d6','#0d366b']); s=pd.read_csv(RES/'stations.csv')
f,ax=plt.subplots(1,2,figsize=(7.4,4.3),sharey=True)
for x,c,t in zip(ax,('rcal','rord'),('(a) Calendar days','(b) Ordinary days')):
    for _,g in s.groupby('linea'):
        g=g.reset_index(drop=True); q=g[['lon','lat']].values; 
        from scipy.sparse.csgraph import minimum_spanning_tree as mst
        d=np.hypot((q[:,None,0]-q[None,:,0])*.94,q[:,None,1]-q[None,:,1])+1e-9; np.fill_diagonal(d,0); r=mst(d).tocoo()
        for i,j in zip(r.row,r.col): x.plot(q[[i,j],0],q[[i,j],1],color='#d5d4cd',lw=1.1,zorder=1)
    sc=x.scatter(s.lon,s.lat,c=100*s[c],s=6+s['mean']/900,cmap=cm,vmin=100*s[c].quantile(.05),vmax=100*s[c].quantile(.95),edgecolor='white',lw=.5,zorder=3); x.set_aspect(1/.944); x.set_title(t,loc='left',fontsize=9,weight='bold'); x.set_xlabel('Longitude (°)'); x.locator_params(nbins=5); b=f.colorbar(sc,ax=x,shrink=.7,pad=.02,extend='both'); b.set_label('Critical station-days (%)',fontsize=8); b.outline.set_visible(False)
ax[0].set_ylabel('Latitude (°)'); f.tight_layout(); f.savefig(FIG/'Figure_5.png')
