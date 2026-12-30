"""Decision-aligned model, step 1: features with neighbour cover, and replay-consistent value targets for every ground-hour 2021-2026."""
import pandas as pd, numpy as np
P=pd.read_parquet('panel2.parquet'); G=sorted(P.g.unique()); NG=len(G); hrs=np.array(sorted(P.thour.unique())); H=len(hrs); P=P.sort_values(['g','thour']).reset_index(drop=True)
assert len(P)==NG*H
d=pd.read_parquet('inc2.parquet',columns=['t_call','tmin','IncidentStationGround','Easting_rounded','Northing_rounded','att','late6','out_of_ground','standby_fp','oog_class','ground_busy','ground_cap','thour'])
cen=d.dropna(subset=['Easting_rounded']).groupby('IncidentStationGround')[['Easting_rounded','Northing_rounded']].median().loc[G].values; D=np.sqrt(((cen[:,None]-cen[None])**2).sum(-1))/1000; np.save('dv/dist.npy',D)
gi={g:i for i,g in enumerate(G)}; t0=pd.Timestamp(hrs[0]); hm=(np.arange(H)*60).astype(int)
# minute-resolution own-pump state sampled at hour start and 30 min earlier
st=pd.read_parquet('station_busy_events.parquet'); B=np.zeros((NG,H),np.float32); B30=np.zeros_like(B); since=np.zeros_like(B)
for g,s in st.groupby('stn'):
    if g not in gi: continue
    t=((s.t-t0).dt.total_seconds()/60).values.astype(int); b=np.r_[0,s.busy.values.clip(0)]
    k=np.searchsorted(t,hm,side='right'); B[gi[g]]=b[k]; k2=np.searchsorted(t,hm-30,side='right'); B30[gi[g]]=b[k2]; since[gi[g]]=np.minimum(hm-np.r_[-9999,t][k],600)
cap=P.cap.values.reshape(NG,H).astype(np.float32); free=np.clip(cap-B,0,None); F=free; assert np.allclose(np.minimum(P.g_free.values.reshape(NG,H),9),F,atol=1e-3) or print('free mismatch',(P.g_free.values.reshape(NG,H)!=F).mean())
o=np.argsort(D+np.eye(NG)*1e6,1)
X={}
for k in(3,6,10): X[f'nb_free{k}']=np.stack([F[o[i,:k]].sum(0) for i in range(NG)]); X[f'nb_fr{k}']=np.stack([(F[o[i,:k]].sum(0)/cap[o[i,:k]].sum(0)) for i in range(NG)])
inf=99.; d1=np.zeros((NG,H),np.float32); d2=np.zeros_like(d1)
for i in range(NG):
    dd=np.where(F[o[i,:25]]>0,D[i,o[i,:25]][:,None],inf); s=np.partition(dd,1,axis=0); d1[i]=s[0]; d2[i]=s[1]
X['near_free_km']=d1; X['near2_free_km']=d2; X['near_static_km']=np.repeat(D[np.arange(NG),o[:,0]][:,None],H,1); X['near_excess']=d1-X['near_static_km']
X['since']=since; X['busy30']=B30; X['nb_busy_chg']=np.stack([(B[o[i,:6]]-B30[o[i,:6]]).sum(0) for i in range(NG)])
# calls in the last 15 and 60 min, own and neighbours
q=d[d.IncidentStationGround.isin(gi)]; m=((q.tmin-t0).dt.total_seconds()/60).values.astype(int); c=q.IncidentStationGround.map(gi).values
def win(w):
    A=np.zeros((NG,H),np.float32); h=m//60+1; ok=((h*60-m)<=w)&(h<H); np.add.at(A,(c[ok],h[ok]),1); return A
n15=win(15); n60=win(60); X['n15']=n15; X['nb_n60']=np.stack([n60[o[i,:6]].sum(0) for i in range(NG)]); X['nb_n15']=np.stack([n15[o[i,:6]].sum(0) for i in range(NG)])
L=pd.read_parquet('city_load2_min.parquet').city_load.values; X['load_chg30']=np.repeat((L[hm]-L[np.maximum(hm-30,0)])[None],NG,0)
for k,v in X.items(): P[k]=v.astype(np.float32).ravel()
# targets as in the main replay: first out-of-ground call from minute 15; donor calls that take the last free pump
a=d[d.att.notna()&d.IncidentStationGround.isin(gi)].copy(); tr=a[a.t_call<'2025-01-01']
sb=tr[tr.standby_fp==1]; pool=1-sb.late6.mean(); z=sb.groupby('IncidentStationGround').late6.agg(['mean','size']); on=(1-z['mean']).where(z['size']>=30)
sg=pd.Series(G).map(on).fillna(pool).values; li=tr[tr.out_of_ground==0].groupby('IncidentStationGround').late6.mean(); lo=tr[tr.out_of_ground==1].groupby('IncidentStationGround').late6.mean()
dl=np.clip(pd.Series(G).map(lo).fillna(.59).values-pd.Series(G).map(li).fillna(.21).values,0,None); np.savez('dv/const.npz',sg=sg,dl=dl,G=np.array(G))
a['i']=a.IncidentStationGround.map(gi); a['h']=((a.thour-t0).dt.total_seconds()/3600).astype(int); a=a.sort_values('t_call')
f=a[(a.out_of_ground==1)&(a.t_call.dt.minute>=15)].drop_duplicates(['i','h']); Y=np.zeros((NG,H),np.float32); O=np.zeros((NG,H),np.int8); LL=np.zeros((NG,H),np.int8)
O[f.i,f.h]=1; LL[f.i,f.h]=f.late6.astype(int); Y[f.i,f.h]=sg[f.i]-(1-f.late6.values)
p=a[(a.out_of_ground==0)&(a.ground_busy>=a.ground_cap-1)]; N=np.zeros((NG,H),np.float32); np.add.at(N,(p.i,p.h),1)
P['t_oog']=O.ravel(); P['t_late']=LL.ravel(); P['t_gain']=Y.ravel(); P['t_nloss']=N.ravel(); P['gix']=np.repeat(np.arange(NG),H).astype(np.int16)
for x in P.columns:
    if P[x].dtype=='float64': P[x]=P[x].astype('float32')
P.to_parquet('dv/panel.parquet'); print(P.shape,P.t_oog.mean(),P.t_late.sum()/P.t_oog.sum(),N.mean())
