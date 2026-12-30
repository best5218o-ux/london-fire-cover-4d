"""Quarter-hour version: state features and targets for every ground and quarter hour (all causal at the epoch start)."""
import pandas as pd, numpy as np, gc, json
P=pd.read_parquet('panel2.parquet',columns=['g','thour','cap','wf_precipitation','wf_temperature_2m','wf_wind_gusts_10m','wf_rain3','wf_rain24','wo_precipitation','wo_temperature_2m']).sort_values(['g','thour'])
Z=np.load('dv/const.npz',allow_pickle=True); G=list(Z['G']); NG=len(G); gi={g:i for i,g in enumerate(G)}; D=np.load('dv/dist.npy'); hrs=np.sort(P.thour.unique()); H=len(hrs); t0=pd.Timestamp(hrs[0]); E=H*4; em=np.arange(E)*15
cap=np.repeat(P.cap.values.reshape(NG,H).astype(np.float32),4,1); W={c:np.repeat(P[c].values.reshape(NG,H).astype(np.float32),4,1) for c in P.columns[3:]}; del P
d=pd.read_parquet('inc2.parquet',columns=['t_call','tmin','t_arrive','IncidentStationGround','att','late6','out_of_ground','ground_busy','ground_cap','flood'])
d=d[d.IncidentStationGround.isin(gi)]; mi=lambda s:((s-t0).dt.total_seconds()/60)
c=d.IncidentStationGround.map(gi).values; tm=mi(d.tmin).values.astype(int); st=pd.read_parquet('station_busy_events.parquet'); B=np.zeros((NG,E),np.float32); B30=np.zeros_like(B); since=np.zeros_like(B)
for g,s in st.groupby('stn'):
    if g not in gi: continue
    t=mi(s.t).values.astype(int); b=np.r_[0,s.busy.values.clip(0)]; k=np.searchsorted(t,em,side='right'); B[gi[g]]=b[k]; B30[gi[g]]=b[np.searchsorted(t,em-30,side='right')]; since[gi[g]]=np.minimum(em-np.r_[-9999,t][k],600)
F=np.clip(cap-B,0,None); o=np.argsort(D+np.eye(NG)*1e6,1)
def cnt(minute,who,w=None):   # events per quarter; an event at minute m is known from the next epoch
    A=np.zeros((NG,E),np.float32); q=minute//15+1; ok=(q<E)&(q>=0); np.add.at(A,(who[ok],q[ok]),1 if w is None else w[ok]); return A
def roll(A,n):
    C=np.cumsum(A,1,dtype=np.float64); C=np.c_[np.zeros(len(A)),C]; hi=np.arange(1,A.shape[1]+1); return (C[:,hi]-C[:,np.maximum(hi-n,0)]).astype(np.float32)
n=cnt(tm,c); fl=cnt(tm,c,d.flood.values); la=d.att.notna()&(d.late6==1); lt=cnt(np.ceil(mi(d.t_arrive[la])).values.astype(int),c[la.values])
X={}; ep=pd.DatetimeIndex(t0+pd.to_timedelta(em,unit='min')); R=lambda v:np.repeat(np.asarray(v,np.float32)[None],NG,0)
X['gid']=np.repeat(np.arange(NG,dtype=np.float32)[:,None],E,1); X['tod']=R(ep.hour+ep.minute/60); X['dow']=R(ep.dayofweek); X['month']=R(ep.month); X.update(W)
L=pd.read_parquet('city_load2_min.parquet').city_load.values; X['load']=R(L[em]); X['load_chg30']=R(L[em]-L[np.maximum(em-30,0)]); X['cap']=cap; X['free']=F; X['busy']=B; X['busy30']=B30; X['since']=since
for nm,k in(('l15',1),('l1h',4),('l3h',12),('l24h',96)): X['n_'+nm]=roll(n,k)
for nm,k in(('l1h',4),('l3h',12),('l24h',96)): X['late_'+nm]=roll(lt,k)
X['fl_l3h']=roll(fl,12)
for nm,A in(('n',n),('late',lt),('fl',fl)):
    s=A.sum(0,keepdims=True)
    for k,z in((1,'15'),(4,'1h'),(12,'3h')): X[f'c_{nm}_{z}']=np.repeat(roll(s,k),NG,0)
for k in(3,6,10): X[f'nb_free{k}']=np.stack([F[o[i,:k]].sum(0) for i in range(NG)]); X[f'nb_fr{k}']=np.stack([F[o[i,:k]].sum(0)/cap[o[i,:k]].sum(0) for i in range(NG)])
a1=np.zeros((NG,E),np.float32); a2=np.zeros_like(a1)
for i in range(NG): s=np.partition(np.where(F[o[i,:25]]>0,D[i,o[i,:25]][:,None],99.),1,axis=0); a1[i],a2[i]=s[0],s[1]
X['near1']=a1; X['near2']=a2; X['near_ex']=a1-D[np.arange(NG),o[:,0]][:,None]; X['nb_chg']=np.stack([(B[o[i,:6]]-B30[o[i,:6]]).sum(0) for i in range(NG)]); X['nb_n1h']=np.stack([X['n_l1h'][o[i,:6]].sum(0) for i in range(NG)]); X['nb_n15']=np.stack([X['n_l15'][o[i,:6]].sum(0) for i in range(NG)])
# targets: first out-of-ground arrival among calls in [e+15,e+75); donor last-pump calls in [e,e+75)
a=d.att.notna().values; tc=mi(d.t_call).values; og=a&(d.out_of_ground.values==1); T1=np.zeros((NG,E),np.int8); TL=np.zeros((NG,E),np.int8); TN=np.zeros((NG,E),np.int8); lb=d.late6.values
ls=a&(d.out_of_ground.values==0)&(d.ground_busy.values>=d.ground_cap.values-1); ev={}
for i in range(NG):
    k=og&(c==i); t=np.sort(tc[k]); lv=lb[k][np.argsort(tc[k])]; u=np.searchsorted(t,em+15); v=np.searchsorted(t,em+75); T1[i]=u<v; TL[i]=np.where(u<v,np.r_[lv,0][np.minimum(u,len(t))],0)
    s=np.sort(tc[ls&(c==i)]); TN[i]=np.minimum(np.searchsorted(s,em+75)-np.searchsorted(s,em),100); ev[f'o{i}']=t; ev[f'l{i}']=lv; ev[f's{i}']=s
np.savez('dv/events.npz',**ev); names=list(X); M=np.lib.format.open_memmap('dv/X15.npy',mode='w+',dtype=np.float32,shape=(NG*E,len(names)))
for j,k in enumerate(names): M[:,j]=X[k].ravel(); X[k]=None
M.flush(); np.savez('dv/y15.npz',T1=T1,TL=TL,TN=TN,F=F.astype(np.int8),cap=cap.astype(np.int8),ep=ep.values); json.dump(names,open('dv/names.json','w')); print(M.shape,names,T1.mean(),TN.mean())
