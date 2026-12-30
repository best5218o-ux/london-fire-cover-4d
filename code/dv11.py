"""Final fits. Credit scopes: all = any first call served from elsewhere; own = only if an own pump was committed; none = only if all own pumps were committed.
Donor loss: own calls that took the last pump, plus on-time first arrivals elsewhere by the donor's last pump."""
import lightgbm as lgb, gc
exec(open('sim9.py').read()); names=json.load(open('dv/names.json')); M=np.load('dv/X15.npy',mmap_mode='r'); em=np.arange(E)*15
# loss events
sb_=pd.read_parquet('station_busy_events.parquet'); BT={g:(((s.t-t0).dt.total_seconds()/60).values,s.busy.values.clip(0)) for g,s in sb_.groupby('stn') if g in gi}
z=d[(d.out_of_ground==1)&(d.standby_fp!=1)].copy(); z['j']=z.FirstPumpArriving_DeployedFromStation.map(gi) if 'FirstPumpArriving_DeployedFromStation' in z else pd.read_parquet('inc2.parquet',columns=['FirstPumpArriving_DeployedFromStation']).loc[z.index].iloc[:,0].map(gi)
z=z[z.j.notna()]; z['j']=z.j.astype(int); capy=Y['cap']; k=np.zeros(len(z),int); fl=np.floor(z.m.values)
for j in range(NG):
    s=z.j.values==j
    if s.any() and Gn[j] in BT: t,b=BT[Gn[j]]; q=np.searchsorted(t,fl[s],side='right')-1; k[s]=np.where(q>=0,b[np.maximum(q,0)],0)
ce=np.clip((fl//15).astype(int),0,E-1); z=z[(k>=capy[z.j.values,ce]-1)&(z.late6.values==0)]; print('elsewhere last-pump on-time events',len(z))
m_=np.r_[ig.m.values,z.m.values]; k_=np.r_[ig.i.values,z.j.values]; v_=np.r_[dl[ig.i.values],np.ones(len(z))]; o=np.argsort(m_,kind='stable'); m_,k_,v_=m_[o],k_[o],v_[o]; np.savez('dv/loss_events.npz',m=m_,k=k_,v=v_)
LSX=[(m_[k_==i],np.r_[0,np.cumsum(v_[k_==i])]) for i in range(NG)]
cl=og.oog_class.values; SC={'all':np.ones(len(og),bool),'own':np.isin(cl,['A_all_own_committed','B_some_committed']),'none':cl=='A_all_own_committed'}
rng=np.random.default_rng(3)
def rows(lo,hi): return np.concatenate([g*E+(s:=np.arange(lo,hi,4))+rng.integers(0,4,len(s)) for g in range(NG)])
rt,rv=rows(0,e25),rows(e25,eT); XT,XV=M[rt],M[rv]; CAL=['gid','tod','dow','month']; ALL=[n for n in names if not n.startswith('wf_')]; capv=Y['cap'].ravel()
base=dict(learning_rate=.04,num_leaves=31,min_data_in_leaf=800,feature_fraction=.7,bagging_fraction=.8,bagging_freq=1,lambda_l2=5.,verbose=-1,num_threads=2,seed=1)
J=[]
for sc,ok in SC.items():
    T1=np.zeros((NG,E),np.int8); TL=np.zeros((NG,E),np.int8)
    for i in range(NG):
        s=og.i.values==i; t=OT[i]; u=np.searchsorted(t,em+15); v=np.searchsorted(t,em+75); q=np.minimum(u,len(t)-1); a=(u<v)&ok[s][q]; T1[i]=a; TL[i]=np.where(a,og.late6.values[s][q],0)
    J+=[('F_oog_'+sc,T1.ravel(),None,'binary'),('F_late_'+sc,TL.ravel(),T1.ravel()==1,'binary')]
TV=np.zeros((NG,E),np.float32)
for i in range(NG): a,b=np.searchsorted(LSX[i][0],em),np.searchsorted(LSX[i][0],em+75); TV[i]=LSX[i][1][b]-LSX[i][1][a]
J.append(('F_loss',TV.ravel(),capv>=2,'tweedie'))
import os
for tn,y,mk,ob in J:
    for sn,cols in(('all',ALL),('cal',CAL)):
        f=f'dv/p15_{tn}_{sn}.npy'
        if os.path.exists(f): continue
        ci=[names.index(c) for c in cols]; a=np.ones(len(rt),bool) if mk is None else mk[rt]; b=np.ones(len(rv),bool) if mk is None else mk[rv]
        Dt=lgb.Dataset(XT[a][:,ci],y[rt][a],feature_name=cols,categorical_feature=['gid']); Dv=lgb.Dataset(XV[b][:,ci],y[rv][b],reference=Dt,feature_name=cols,categorical_feature=['gid'])
        m=lgb.train({**base,'objective':ob},Dt,1000,valid_sets=[Dv],callbacks=[lgb.early_stopping(50,verbose=False)]); del Dt,Dv; gc.collect(); p=np.zeros((NG,E-e25),np.float32)
        for g in range(NG): p[g]=m.predict(M[g*E+e25:(g+1)*E][:,ci])
        np.save(f,p); print(tn,sn,m.best_iteration,flush=True)
print('done')
