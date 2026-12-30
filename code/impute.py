"""Sensitivity: fill in the pumps missing from the open mobilisation file, under two pump counts (usage: impute.py DELAY [PumpCount|NumPumpsAttending]).
For each incident with more attending pumps than published mobilisations, the missing pumps are taken from the nearest stations that have an
uncommitted pump at that time (closest-first dispatch), are committed `delay` min after the call by assumption (2 min where no mobilisation was published), and stay for the incident's mean pump time.
Then own-ground commitment, citywide load and the Table 2 models are recomputed."""
import pandas as pd, numpy as np, json, pyfixest as pf, gc, sys
b2=open('build2.py').read(); exec(b2[:b2.index("# city-wide committed pumps")])
st=pd.read_csv('stations.csv'); ST=st['name'].tolist(); XY=st[['e','nn']].values.astype(float); ix={n:i for i,n in enumerate(ST)}
C=['IncidentNumber','t_call','tmin','Easting_rounded','Northing_rounded','NumPumpsAttending','PumpMinutesRounded','PumpCount','IncidentStationGround','att','late6','out_of_ground','temperature_2m','precipitation','IncidentGroup','PropertyCategory','yr','ground_cap','ground_busy','city_load','oog_class']
d=pd.read_parquet('inc2.parquet',columns=C); pub=m.groupby('IncidentNumber').size(); d['pub']=d.IncidentNumber.map(pub).fillna(0); CNT=sys.argv[2] if len(sys.argv)>2 else 'PumpCount'; d['att_n']=pd.to_numeric(d[CNT],errors='coerce').fillna(0); d['miss']=(d.att_n-d['pub']).clip(lower=0).astype(int); print('missing pumps',d.miss.sum())
t0=pd.Timestamp('2021-01-01'); mn=lambda s: ((s-t0).dt.total_seconds()/60).values
delay=float(sys.argv[1]) if len(sys.argv)>1 else 15
# events: published commitments by home station + sequential imputation in time order
capm={(y,h):c for y,h,c in cap.itertuples(index=False)} if list(cap.columns)==['CalYear','home','cap'] else {(r.CalYear,r.home):r.cap for r in cap.itertuples()}
ev=[(a,1,ix[h],1) for a,h in zip(np.floor(mn(m.DateAndTimeMobilised))+1,m.home) if h in ix]+[(b,0,ix[h],-1) for b,h in zip(np.ceil(mn(m.t_end)),m.home) if h in ix]
q=d[(d.miss>0)].copy(); q['s']=mn(q.t_call)+np.where(q['pub']>0,delay,2); dur=(pd.to_numeric(q.PumpMinutesRounded,errors='coerce')/pd.to_numeric(q.PumpCount,errors='coerce').clip(lower=1)).clip(10,600).fillna(45).values
ev+= [(s,2,i,0) for i,s in enumerate(q.s.values)]; ev.sort(key=lambda x:(x[0],x[1])); import heapq
busy=np.zeros(len(ST),int); QX=q[['Easting_rounded','Northing_rounded']].values.astype(float); ms=q.miss.values; yr=q.yr.values; CP={y:np.array([capm.get((y,n),1) for n in ST]) for y in range(2021,2027)}; pend=[]; imp=[]; short=0
for t,k,a,v in ev:
    while pend and pend[0][0]<=t: busy[heapq.heappop(pend)[1]]-=1
    if k<2: busy[a]+=v; continue
    o=np.argsort(((XY-QX[a])**2).sum(1)); need=ms[a]; c=CP[yr[a]]
    for j in o:
        while need and busy[j]<c[j]: busy[j]+=1; need-=1; heapq.heappush(pend,(t+dur[a],j)); imp.append((t,t+dur[a],j))
        if not need: break
    short+=need
I=pd.DataFrame(imp,columns=['a','b','j']); print('imputed',len(I),'could not place',short)
N=int(mn(pd.Series([pd.Timestamp('2026-11-02')]))[0]); add=np.zeros(N+2000); np.add.at(add,(np.floor(I.a)+1).astype(int),1); np.add.at(add,np.ceil(I.b).astype(int).clip(upper=N+1999),-1); add=add.cumsum(); tm=mn(d.tmin).astype(int); d['load2']=d.city_load+add[tm]
z=pd.concat([pd.DataFrame({'t':np.floor(I.a)+1,'j':I.j,'v':1}),pd.DataFrame({'t':np.ceil(I.b),'j':I.j,'v':-1})]).groupby(['j','t']).v.sum().reset_index().sort_values(['j','t']); z['x']=z.groupby('j').v.cumsum(); d['j']=d.IncidentStationGround.map(ix); d['t']=tm.astype(float); d=d.sort_values('t'); r=pd.merge_asof(d[['t','j']].dropna().astype({'j':int}),z.sort_values('t')[['t','j','x']],on='t',by='j'); d.loc[d.j.notna(),'x']=r.x.values; d['gb2']=np.minimum(d.ground_busy+d.x.fillna(0).clip(lower=0),d.ground_cap)
f=d[d.att.notna()].copy(); f['heat']=(f.temperature_2m>=25).astype(int); f['wet']=(f.precipitation>=.5).astype(int); f['late']=f.late6*100.; f['oog']=f.out_of_ground; f['o']=f.oog*100.
f['c1']=((f.oog==1)&(f.ground_busy==0))*100.; f['c2']=((f.oog==1)&(f.gb2==0))*100.
_w=d.temperature_2m>=25; o=dict(count=CNT,per100=[round(100*float(d.miss[~_w].mean()),1),round(100*float(d.miss[_w].mean()),1)],no_published=[int(((d['pub']==0)&(d.miss>0)).sum()),int(d.miss[d['pub']==0].sum())],no_published_no_att=round(float(d.att[(d['pub']==0)&(d.miss>0)].isna().mean()),3),not_placed=int(short),delay_min=delay,missing=int(d.miss.sum()),imputed=len(I),mean_load=[round(float(f.city_load.mean()),2),round(float(f.load2.mean()),2)]); 
for h,g in f.groupby('heat'): o['heat' if h else 'normal']=dict(none_committed_pub=round(g.c1.mean(),2),none_committed_imp=round(g.c2.mean(),2),load_pub=round(g.city_load.mean(),2),load_imp=round(g.load2.mean(),2))
o['none_share_of_oog']=[round(float(f.c1.sum()/f.o.sum()),3),round(float(f.c2.sum()/f.o.sum()),3)]
f['hr']=f.t_call.dt.hour; f['dow']=f.t_call.dt.dayofweek; f['mon']=f.t_call.dt.month; f['wk']=pd.factorize(f.t_call.dt.to_period('W'))[0]; f['cell']=pd.factorize((f.Easting_rounded//500).astype(str)+'_'+(f.Northing_rounded//500).astype(str)+'_'+f.IncidentStationGround.astype(str))[0]
for c in ('IncidentGroup','PropertyCategory','IncidentStationGround'): f[c]=pd.factorize(f[c])[0]
FE='hr+dow+mon+yr+IncidentGroup+PropertyCategory+IncidentStationGround'; f=f[['late','heat','wet','oog','o','c1','c2','city_load','load2','ground_busy','gb2','ground_cap','hr','dow','mon','yr','wk','cell','IncidentGroup','PropertyCategory','IncidentStationGround']]; gc.collect()
def co(y,x,g=f,ex=''):
    M=pf.feols(f'{y} ~ {x}|{FE}{ex}',data=g,vcov={'CRV1':'wk'},store_data=False,copy_data=False).tidy(); gc.collect(); return {v:[round(float(M.loc[v,'Estimate']),2),round(float(M.loc[v,'Std. Error']),2)] for v in('heat','wet')}
o['M1']=co('late','heat+wet'); o['M2']=co('late','heat+wet+oog'); o['M3_pub']=co('late','heat+wet+oog+city_load+ground_busy'); o['M3_imp']=co('late','heat+wet+oog+load2+gb2')
o['none_rise_pub']=co('c1','heat+wet'); o['none_rise_imp']=co('c2','heat+wet')
g=f[f.gb2==0]; o['free_n']=len(g); o['free_cell_imp']=co('o','heat+wet',g,'+cell'); 
for k in('pub','imp'): o['share_'+k]={v:round(1-o['M3_'+k][v][0]/o['M1'][v][0],2) for v in('heat','wet')}
for h,u in f[f.oog==0].groupby('heat'): pass
new=(f.gb2>=f.ground_cap)&(f.ground_busy<f.ground_cap); old=f.ground_busy>=f.ground_cap
o['own_first_when_all_committed']=dict(newly_marked=round(100*float((f.oog[new]==0).mean()),1),recorded=round(100*float((f.oog[old]==0).mean()),1))
json.dump(o,open(f'res3_impute{int(delay)}_{CNT}.json','w'),indent=1,default=float); print(json.dumps(o,indent=1,default=float))
