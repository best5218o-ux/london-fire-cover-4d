"""(a) Sensitivity to make-up mobilisations missing from the open mobilisation file; (b) replay with donors restricted to nearby grounds."""
import pandas as pd, numpy as np, json, pyfixest as pf
from pyproj import Transformer
res={}
m=pd.concat([pd.read_csv('raw/LFB%20Mobilisation%20data%20from%202021%20-%202024.csv',usecols=['IncidentNumber'],low_memory=False),pd.read_csv('raw/LFB%20Mobilisation%20data%20from%202025.csv',usecols=['IncidentNumber'],low_memory=False)])
c=m.IncidentNumber.astype(str).value_counts()
D=pd.read_parquet('inc2.parquet'); D['IncidentNumber']=D.IncidentNumber.astype(str)
D['miss']=(D.PumpCount.fillna(0)-D.IncidentNumber.map(c).fillna(0)).clip(lower=0)
res['missing_pumps_total']=int(D.miss.sum()); res['pumpcount_total']=int(D.PumpCount.sum())
D['heat']=(D.temperature_2m>=25).astype(int)
res['missing_per100_by_heat']=(D.groupby('heat').miss.mean()*100).round(1).to_dict()
# exposure: missing pumps on incidents called in the previous 3 hours, city-wide
D=D.sort_values('t_call'); s=D.set_index('t_call').miss
roll=s.rolling('3h').sum().values - D.miss.values
D['miss3h']=roll
d=D[D.att.notna()].copy()
d['wet']=(d.precipitation>=0.5).astype(int); d['late']=d.late6*100; d['oog']=d.out_of_ground
d['hr']=d.t_call.dt.hour; d['dow']=d.t_call.dt.dayofweek; d['mon']=d.t_call.dt.month; d['wk']=d.t_call.dt.to_period('W').astype(str)
for k in ['IncidentGroup','PropertyCategory','IncidentStationGround']: d[k]=d[k].astype('category')
FE='hr+dow+mon+yr+IncidentGroup+PropertyCategory+IncidentStationGround'
sub=d[d.miss3h==0]
res['clean_subset_n']=len(sub); res['clean_subset_share']=round(len(sub)/len(d),3)
res['clean_oog_class']=sub.oog_class.value_counts(normalize=True).round(4).to_dict()
res['clean_oog_class_heat']=sub[sub.heat==1].oog_class.value_counts(normalize=True).round(4).to_dict()
def co(x,f):
    t=pf.feols(f,data=x,vcov={'CRV1':'wk'}).tidy(); return {k:[round(float(t.loc[k,'Estimate']),3),round(float(t.loc[k,'Std. Error']),3)] for k in ['heat','wet']}
for nm,x in [('clean',sub)]:
    r={'M1':co(x,f'late ~ heat+wet | {FE}'),'M2':co(x,f'late ~ heat+wet+oog | {FE}'),'M3':co(x,f'late ~ heat+wet+oog+city_load+ground_busy | {FE}')}
    r['share_oog']={k:round(1-r['M2'][k][0]/r['M1'][k][0],3) for k in ['heat','wet']}
    r['share_oog_load']={k:round(1-r['M3'][k][0]/r['M1'][k][0],3) for k in ['heat','wet']}
    res['fe_'+nm]=r
print(json.dumps(res,indent=1))
# (b) nearby-donor replay
T=pd.read_parquet('sim2_main_y_oog_late.parquet')
cen=D.dropna(subset=['Easting_rounded']).groupby('IncidentStationGround')[['Easting_rounded','Northing_rounded']].median()
grounds=sorted(T.g.unique()); gi={g:i for i,g in enumerate(grounds)}; XY=cen.loc[grounds].values
dist=np.sqrt(((XY[:,None,:]-XY[None,:,:])**2).sum(-1))/1000
hours=sorted(T.thour.unique()); hi={h:i for i,h in enumerate(hours)}; H,NG=len(hours),len(grounds)
def grid(v):
    A=np.zeros((H,NG)); A[T.thour.map(hi).values,T.g.map(gi).values]=v; return A
rng=np.random.default_rng(9); T['p_rand']=rng.random(len(T))
S={k:grid(T[c].fillna(0).values) for k,c in [('random','p_rand'),('climatology','p_clim'),('lr4','p_lr4'),('ai','p_full')]}
G=grid(T.gain.values); P=grid(T.pen.values); cap=T.groupby('g').cap.first().loc[grounds].values
T['stress']=(T.wf_temperature_2m>=25)|(T.wf_precipitation>=0.5)
hr=T.groupby('thour').agg(wx=('stress','max'),load=('city_load_t','max'),ai=('p_full','sum')).reindex(hours)
R=json.load(open('res2_sim_y_oog_late.json'))['thresholds']
trig={'every_hour':np.arange(H),'weather_rule':np.where(hr.wx.values)[0],'load_rule':np.where(hr.load.values>=R['load'])[0],'ai_rule':np.where(hr.ai.values>=R['ai_city_sum'])[0]}
def run(sc,K,hs,maxkm):
    g=pe=mv=0; dk=[]
    for h in hs:
        s=sc[h]; order=np.argsort(-s,kind='stable'); rec=order[:K]; used=set(rec)
        donors=np.argsort(s,kind='stable')
        for r in rec:
            cand=[j for j in donors if cap[j]>=2 and j not in used and dist[r,j]<=maxkm]
            if not cand: continue
            j=cand[0]; used.add(j); g+=G[h,r]; pe+=P[h,j]; mv+=1; dk.append(dist[r,j])
    return round(1000*(g-pe)/max(mv,1),2), mv, round(float(np.median(dk)) if dk else 0,1)
out={}
for km in [8,999]:
    for K in [3]:
        for sn in S: out[f'km{km}_every_K{K}_{sn}']=run(S[sn],K,trig['every_hour'],km)
    for tn in ['weather_rule','load_rule','ai_rule']:
        for sn in S: out[f'km{km}_{tn}_K5_{sn}']=run(S[sn],5,trig[tn],km)
res['nearby_donor']=out
# straight-line distance of unconstrained main pairing (K=3 AI)
print(json.dumps(out,indent=1))
json.dump(res,open('res2_robust3.json','w'),indent=1)
