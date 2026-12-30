"""Subgroups (dwelling incidents, AFAs, outdoor/secondary fires), heat x OOG interaction, excluding 2026, call mix in heat."""
import pandas as pd, numpy as np, json, pyfixest as pf
d=pd.read_parquet('inc2.parquet'); d=d[d.att.notna()].copy()
d['heat']=(d.temperature_2m>=25).astype(int); d['wet']=(d.precipitation>=0.5).astype(int)
d['late']=d.late6*100; d['oog']=d.out_of_ground
d['hr']=d.t_call.dt.hour; d['dow']=d.t_call.dt.dayofweek; d['mon']=d.t_call.dt.month; d['wk']=d.t_call.dt.to_period('W').astype(str)
for k in ['IncidentGroup','PropertyCategory','IncidentStationGround']: d[k]=d[k].astype('category')
FE='hr+dow+mon+yr+IncidentGroup+PropertyCategory+IncidentStationGround'
d['state']=np.where(d.heat==1,'heat',np.where(d.wet==1,'wet','normal'))
res={}
res['mix_by_state']=d.groupby('state').StopCodeDescription.value_counts(normalize=True).unstack().round(4).fillna(0)[['AFA','Special Service','False alarm - Good intent','Primary Fire','Secondary Fire']].to_dict(orient='index')
res['outdoor_share_by_state']=d.groupby('state').apply(lambda x:(x.PropertyCategory.isin(['Outdoor','Outdoor Structure'])).mean()).round(4).to_dict()
def three(x):
    t1=pf.feols(f'late ~ heat+wet | {FE}',data=x,vcov={'CRV1':'wk'}).tidy(); t2=pf.feols(f'late ~ heat+wet+oog | {FE}',data=x,vcov={'CRV1':'wk'}).tidy(); t3=pf.feols(f'late ~ heat+wet+oog+city_load+ground_busy | {FE}',data=x,vcov={'CRV1':'wk'}).tidy()
    o={'n':len(x),'heat_n':int(x.heat.sum())}
    for k in ['heat','wet']:
        b1,s1=t1.loc[k,'Estimate'],t1.loc[k,'Std. Error']; b2=t2.loc[k,'Estimate']; b3=t3.loc[k,'Estimate']
        o[k]=dict(b1=round(float(b1),2),se1=round(float(s1),2),b2=round(float(b2),2),b3=round(float(b3),2),share2=round(float(1-b2/b1),2),share3=round(float(1-b3/b1),2))
    return o
subs={'dwelling':d.PropertyCategory=='Dwelling','afa':d.StopCodeDescription=='AFA','outdoor':d.PropertyCategory.isin(['Outdoor','Outdoor Structure']),
      'not_outdoor':~d.PropertyCategory.isin(['Outdoor','Outdoor Structure']),'fires':d.IncidentGroup=='Fire','excl_2026':d.t_call<'2026-01-01'}
for nm,msk in subs.items():
    x=d[msk].copy()
    for k in ['IncidentGroup','PropertyCategory','IncidentStationGround']: x[k]=x[k].cat.remove_unused_categories()
    res['sub_'+nm]=three(x); print(nm,res['sub_'+nm],flush=True)
t=pf.feols(f'late ~ heat+wet+oog+heat:oog+wet:oog | {FE}',data=d,vcov={'CRV1':'wk'}).tidy()
res['interaction']={k:[round(float(t.loc[k,'Estimate']),2),round(float(t.loc[k,'Std. Error']),2)] for k in t.index}
print(json.dumps(res,indent=1)); json.dump(res,open('res2_extra3.json','w'),indent=1)
