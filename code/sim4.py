"""Calendar-only GBM targeting, budget-matched triggers (threshold quantiles from validation matching weather-rule frequency), nearby donors (<=8 km)."""
import pandas as pd, numpy as np, json
T=pd.read_parquet('sim2_main_y_oog_late.parquet'); B=pd.read_parquet('rv/basepred.parquet')
T=T.merge(B[['g','thour','p_cal_only','p_cal+c_n_l1,l3,c_late_l3,busy']].rename(columns={'p_cal+c_n_l1,l3,c_late_l3,busy':'p_cal_ops'}),on=['g','thour'])
V=pd.read_parquet('valid_pred2_y_oog_late.parquet'); P=pd.read_parquet('panel2.parquet',columns=['g','thour','wf_temperature_2m','wf_precipitation'])
V=V.merge(P,on=['g','thour'],how='left'); V['stress']=(V.wf_temperature_2m>=25)|(V.wf_precipitation>=0.5)
Vh=V.groupby('thour').agg(ai=('p_full','sum'),load=('city_load_t','max'),wx=('stress','max'))
f=Vh.wx.mean(); thr_ai=Vh.ai.quantile(1-f); thr_load=Vh.load.quantile(1-f)
rng=np.random.default_rng(9); T['p_rand']=rng.random(len(T)); T['stress']=(T.wf_temperature_2m>=25)|(T.wf_precipitation>=0.5)
hr=T.groupby('thour').agg(ai=('p_full','sum'),load=('city_load_t','max'),wx=('stress','max'))
trig={'every_hour':hr.index,'weather_rule':hr[hr.wx].index,'load_matched':hr[hr.load>=thr_load].index,'ai_matched':hr[hr.ai>=thr_ai].index}
def ev(sc,K,hs):
    X=T[T.thour.isin(hs)]; r=X[X.groupby('thour')[sc].rank(ascending=False,method='first')<=K]
    Xd=X[X.cap>=2]; dn=Xd[Xd.groupby('thour')[sc].rank(ascending=True,method='first')<=K]
    return 1000*(r.gain.sum()-dn.pen.sum())/len(r)
S={'random':'p_rand','climatology':'p_clim','cal_gbm':'p_cal_only','cal_ops_gbm':'p_cal_ops','lr4':'p_lr4','ai':'p_full'}
out={'validation_weather_freq':round(float(f),3),'thr_ai':round(float(thr_ai),3),'thr_load':float(thr_load),'trigger_hours':{k:int(len(v)) for k,v in trig.items()}}
for K,tn in [(3,'every_hour'),(5,'weather_rule'),(5,'load_matched'),(5,'ai_matched')]:
    for sn,sc in S.items(): out[f'{tn}_K{K}_{sn}']=round(ev(sc,K,trig[tn]),2)
# bootstrap ai - cal_gbm every hour K3, and ai_matched+ai vs weather+clim
wk=T.thour.dt.to_period('W'); weeks=wk.unique(); idx=T.groupby(wk).indices; rng=np.random.default_rng(2)
def evx(X,sc,K):
    r=X[X.groupby('thour')[sc].rank(ascending=False,method='first')<=K]; Xd=X[X.cap>=2]; dn=Xd[Xd.groupby('thour')[sc].rank(ascending=True,method='first')<=K]
    return 1000*(r.gain.sum()-dn.pen.sum())/len(r)
bs=[];bs2=[]
for b in range(300):
    pick=rng.choice(len(weeks),len(weeks)); X=pd.concat([T.iloc[idx[weeks[i]]].assign(thour=lambda z,i=i,b=b: z.thour+pd.Timedelta(days=0)) for i in pick[:0]]) if False else None
    rows=np.concatenate([idx[weeks[i]] for i in pick]); X=T.iloc[rows].copy(); X['thour']=X.thour.astype('int64')+np.repeat(np.arange(len(pick)),[len(idx[weeks[i]]) for i in pick])*10**18//10**6
    bs.append(evx(X,'p_full',3)-evx(X,'p_cal_only',3))
out['every_K3_ai_minus_cal_gbm']=[round(out['every_hour_K3_ai']-out['every_hour_K3_cal_gbm'],2)]+[round(float(np.percentile(bs,q)),2) for q in (2.5,97.5)]
print(json.dumps(out,indent=1)); json.dump(out,open('res2_sim4.json','w'),indent=1)
