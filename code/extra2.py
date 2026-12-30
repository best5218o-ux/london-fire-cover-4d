"""Supplementary analyses: delay codes, standby relocations, dose-response,
within-source travel, OOG+load share bootstrap."""
import pandas as pd, numpy as np, json, gc, pyfixest as pf
R='raw/'
m = pd.concat([pd.read_csv(R+'LFB%20Mobilisation%20data%20from%202021%20-%202024.csv', low_memory=False, usecols=['IncidentNumber','PumpOrder','DelayCode_Description','DeployedFromLocation','DeployedFromStation_Name','Resource_Code']),
               pd.read_csv(R+'LFB%20Mobilisation%20data%20from%202025.csv', low_memory=False, usecols=['IncidentNumber','PumpOrder','DelayCode_Description','DeployedFromLocation','DeployedFromStation_Name','Resource_Code'])])
m['IncidentNumber']=m.IncidentNumber.astype(str)
fp = m[m.PumpOrder==1].drop_duplicates('IncidentNumber')
d = pd.read_parquet('inc2.parquet'); d = d[d.att.notna()].copy(); d['IncidentNumber']=d.IncidentNumber.astype(str)
d = d.merge(fp[['IncidentNumber','DelayCode_Description']], on='IncidentNumber', how='left')
d['heat']=(d.temperature_2m>=25).astype(int); d['wet']=(d.precipitation>=0.5).astype(int)
d['state']=np.where(d.heat==1,'heat',np.where(d.wet==1,'wet','normal'))
d['dc']=d.DelayCode_Description.fillna('Not held up')
res={}
res['delay_codes_overall']=d.dc.value_counts(normalize=True).round(4).head(12).to_dict()
res['delay_by_class']=(d.groupby('oog_class').dc.value_counts(normalize=True).unstack().round(4).fillna(0)).to_dict(orient='index')
res['delay_by_state']=(d.groupby('state').dc.value_counts(normalize=True).unstack().round(4).fillna(0)).to_dict(orient='index')
res['delay_by_state_classC']=(d[d.oog_class=='C_none_committed'].groupby('state').dc.value_counts(normalize=True).unstack().round(4).fillna(0)).to_dict(orient='index')
res['standby_fp_by_state']=d.groupby('state').standby_fp.mean().round(4).to_dict()
res['n_by_state']=d.state.value_counts().to_dict()
# dose response and within-source travel
FE='hr+dow+mon+yr+IncidentGroup+PropertyCategory+IncidentStationGround'
d['hr']=d.t_call.dt.hour; d['dow']=d.t_call.dt.dayofweek; d['mon']=d.t_call.dt.month; d['wk']=d.t_call.dt.to_period('W').astype(str)
d['late']=d.late6*100; d['oog']=d.out_of_ground; d['h30']=(d.temperature_2m>=30).astype(int); d['h2530']=((d.temperature_2m>=25)&(d.temperature_2m<30)).astype(int)
for c in ['IncidentGroup','PropertyCategory','IncidentStationGround']: d[c]=d[c].astype('category')
def co(f): 
    t=pf.feols(f,data=d,vcov={'CRV1':'wk'}).tidy(); return {k:[round(float(t.loc[k,'Estimate']),3),round(float(t.loc[k,'Std. Error']),3)] for k in t.index}
res['dose']={'M1':co(f'late ~ h2530+h30+wet | {FE}'),'M2':co(f'late ~ h2530+h30+wet+oog | {FE}'),'M3':co(f'late ~ h2530+h30+wet+oog+city_load+ground_busy | {FE}')}
d['trav']=d.TravelTimeSeconds; d['turn']=d.TurnoutTimeSeconds
res['travel_within_source']=co(f'trav ~ heat+wet+oog | {FE}')
res['turnout']=co(f'turn ~ heat+wet | {FE}')
print(json.dumps(res,indent=1,default=str)[:6000])
json.dump(res,open('res2_extra.json','w'),indent=1,default=str)
# bootstrap of OOG+load share
S0=d[['late','heat','wet','oog','city_load','ground_busy','hr','dow','mon','yr','IncidentGroup','PropertyCategory','IncidentStationGround','wk']].reset_index(drop=True)
idx=S0.groupby('wk').indices; weeks=np.array(list(idx)); rng=np.random.default_rng(5); sh={'heat':[],'wet':[]}
for b in range(100):
    rows=np.concatenate([idx[w] for w in rng.choice(weeks,len(weeks))]); s=S0.iloc[rows]
    m1=pf.feols(f'late ~ heat+wet | {FE}',data=s).coef(); m3=pf.feols(f'late ~ heat+wet+oog+city_load+ground_busy | {FE}',data=s).coef()
    for k in sh: sh[k].append(1-m3[k]/m1[k])
    del s; gc.collect()
res['share_oog_load']={k:[round(float(np.percentile(v,2.5)),3),round(float(np.percentile(v,97.5)),3)] for k,v in sh.items()}
json.dump(res,open('res2_extra.json','w'),indent=1,default=str); print(res['share_oog_load'])
