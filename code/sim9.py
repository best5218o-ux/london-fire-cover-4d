"""Rolling, value-based standby replay (Section 5). Parameters are chosen on January-June 2025 only; the test period is then run once per rule.
Decision every 15 min; pump in place 15 min later; stays until its first out-of-ground call or recall; donor charged while the pump is away and for 45 min after use."""
import pandas as pd, numpy as np, json, sys
exec(open('dv6.py').read().split('def run(')[0]); t0=pd.Timestamp(ep[0]); Gn=list(Z['G']); gi={g:i for i,g in enumerate(Gn)}
d=pd.read_parquet('inc2.parquet',columns=['t_call','att','late6','out_of_ground','standby_fp','oog_class','ground_busy','ground_cap','IncidentStationGround','SecondPumpArriving_AttendanceTime','SecondPumpArriving_DeployedFromStation'])
d=d[d.IncidentStationGround.isin(gi)].copy(); d['i']=d.IncidentStationGround.map(gi); d['m']=(d.t_call-t0).dt.total_seconds()/60; d=d.sort_values('m'); tr=d[d.t_call<'2025-01-01']
w=tr[(tr.standby_fp==1)&(tr.out_of_ground==0)]; pw=1-w.late6.mean()
og=d[(d.out_of_ground==1)]; ig=d[(d.out_of_ground==0)&(d.ground_busy>=d.ground_cap-1)]
x=d[d.SecondPumpArriving_AttendanceTime.notna()].copy(); x['l2']=(x.SecondPumpArriving_AttendanceTime>480).astype(int); x['own2']=x.SecondPumpArriving_DeployedFromStation.astype(str).str.upper().str.strip()==x.IncidentStationGround.str.upper().str.strip()
b=x[x.t_call<'2025-01-01']; d2=b[~b.own2].l2.mean()-b[b.own2].l2.mean(); x=x[x.own2]
def credits(val=None,own=False,late=False):
    s=sg if val is None else np.full(NG,val); c=s[og.i.values]-(1-og.late6.values)
    if own: c=np.where(og.oog_class.isin(['A_all_own_committed','B_some_committed']),c,0)
    if late: c=np.where(og.late6==1,s[og.i.values],0)
    return [c[og.i.values==i] for i in range(NG)]
OT=[og.m.values[og.i.values==i] for i in range(NG)]
def losses(second=False,allc=False):
    q=d[d.out_of_ground==0] if allc else ig; m,k,v=q.m.values,q.i.values,dl[q.i.values]
    if second: m=np.r_[m,x.m.values]; k=np.r_[k,x.i.values]; v=np.r_[v,np.full(len(x),d2)]
    o=np.argsort(m,kind='stable'); m,k,v=m[o],k[o],v[o]; return [(m[k==i],np.r_[0,np.cumsum(v[k==i])]) for i in range(NG)]
C0,L0=credits(),losses()
def run(e,l,lo,hi,K,new,keep,CR=C0,LS=L0,tau=15,back=45,every=1,km=8):
    act={}; away={}; done=np.zeros((hi-lo,3)); trips=0; used=0; near=NB if km==8 else [np.array([j for j in range(NG) if j!=i]) for i in range(NG)]
    def close(r,end,h,u):
        nonlocal trips,used
        j,s=act.pop(r); fin=end+(back if u else 0); a,b=np.searchsorted(LS[j][0],[s,fin]); done[h,1]+=LS[j][1][b]-LS[j][1][a]; done[h,2]+=(end-s)/60; away[j]=fin; trips+=1; used+=u
    for h in range(hi-lo):
        t=(lo+h)*15
        for r in list(act):
            s=act[r][1]; a=np.searchsorted(OT[r],max(s+tau,t-15))
            if a<len(OT[r]) and OT[r][a]<t: done[h,0]+=CR[r][a]; close(r,OT[r][a],h,1)
        if h%every: continue
        for r in list(act):
            if e[h,r]-l[h,act[r][0]]<keep: close(r,t,h,0)
        n=K-len(act)
        if n<=0: continue
        bd={v[0] for v in act.values()}; el=(Cp[:,lo+h]>=2)&(Fr[:,lo+h]>=2)
        for r in np.argsort(-e[h],kind='stable')[:35]:
            if n==0 or e[h,r]<=new: break
            if r in act or r in bd: continue
            c=[j for j in near[r] if el[j] and j not in bd and j not in act and away.get(j,0)<=t]
            if not c: continue
            j=c[int(np.argmin(l[h,c]))]
            if e[h,r]-l[h,j]<=new: continue
            act[r]=(j,t); bd.add(j); n-=1
    for r in list(act): close(r,hi*15,hi-lo-1,0)
    return done,trips,used
def fields(lo,hi):
    ea,la=score('all',lo,hi); ec,lc=score('cal',lo,hi); return {'model':(ea,la),'calendar':(ec,lc),'reactive':(ec+10*(Fr[:,lo:hi].T<=0),lc)}
net=lambda o:o[:,0].sum()-o[:,1].sum()
