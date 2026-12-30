"""Final rolling standby replay. All rules share the same engine, cap (10 pumps at once), threshold grid, and selection on January-June 2025."""
exec(open('sim9.py').read()); q_=np.load('dv/loss_events.npz'); LS=[(q_['m'][q_['k']==i],np.r_[0,np.cumsum(q_['v'][q_['k']==i])]) for i in range(NG)]
x_m,x_i=x.m.values,x.i.values
def with_second():
    m=np.r_[q_['m'],x_m];k=np.r_[q_['k'],x_i];v=np.r_[q_['v'],np.full(len(x_m),d2)];o=np.argsort(m,kind='stable');m,k,v=m[o],k[o],v[o]; return [(m[k==i],np.r_[0,np.cumsum(v[k==i])]) for i in range(NG)]
sb_=pd.read_parquet('station_busy_events.parquet'); BT={}
for g,s in sb_.groupby('stn'):
    if g in gi: BT[gi[g]]=(((s.t-t0).dt.total_seconds()/60).values,s.busy.values.clip(0))
def busy_at(j,t):
    a,b=BT[j]; k=np.searchsorted(a,int(t),side='right')-1; return b[k] if k>=0 else 0
cl=og.oog_class.values; OKS={'all':np.ones(len(og),bool),'own':np.isin(cl,['A_all_own_committed','B_some_committed']),'none':cl=='A_all_own_committed'}
def cred(sc,val=None,late=False):
    s=sg if val is None else np.full(NG,val); c=np.where(og.late6==1,s[og.i.values],0) if late else s[og.i.values]-(1-og.late6.values); c=np.where(OKS[sc],c,0); return [c[og.i.values==i] for i in range(NG)]
CRS={k:cred(k) for k in OKS}
def run(e,l,lo,hi,K,new,keep,CR,LS=LS,tau=15,back=45,km=8,log=None):
    act={}; away={}; done=np.zeros((hi-lo,3)); st=dict(trips=0,used=0,void=0,mx=0); near=NB if km==8 else [np.array([j for j in range(NG) if j!=i]) for i in range(NG)]; top=np.argsort(-e,1,kind='stable')[:,:35]; conc=np.zeros(hi-lo,int)
    def close(r,end,h,u,g=0.):
        j,s=act.pop(r); fin=end+(back if u else tau); a,b=np.searchsorted(LS[j][0],[s,fin]); L=LS[j][1][b]-LS[j][1][a]; done[h,1]+=L; done[h,2]+=(end-s)/60; away[j]=fin; st['trips']+=1; st['used']+=u
        if log is not None: log.append((j,r,int(s),float(end),int(u),float(g),float(L)))
    for h in range(hi-lo):
        t=(lo+h)*15
        for r in list(act):
            s=act[r][1]; a=np.searchsorted(OT[r],max(s+tau,t-15))
            if a<len(OT[r]) and OT[r][a]<t:
                j=act[r][0]; g=CR[r][a]
                if busy_at(j,OT[r][a])>=Cp[j,min((lo+h),E-1)]: g=0.; st['void']+=1     # the lent pump was itself on a job in the record
                done[h,0]+=g; close(r,OT[r][a],h,1,g)
        for r in list(act):
            if e[h,r]-l[h,act[r][0]]<keep: close(r,t,h,0)
        n=K-len(act)
        if n>0:
            bd={v[0] for v in act.values()}; F=Fr[:,lo+h]; C=Cp[:,lo+h]
            for r in top[h]:
                if n==0 or e[h,r]<=new: break
                if r in act or r in bd: continue
                c=[j for j in near[r] if C[j]>=2 and F[j]>=2 and j not in bd and j not in act and away.get(j,0)<=t]
                if not c: continue
                j=c[int(np.argmin(l[h,c]))]
                if e[h,r]-l[h,j]<=new: continue
                act[r]=(j,t); bd.add(j); n-=1
        conc[h]=len(act)
    for r in list(act): close(r,hi*15,hi-lo-1,0)
    st['conc']=conc; return done,st
def ff(n,s,lo,hi): return np.load(f'dv/p15_F_{n}_{s}.npy',mmap_mode='r')[:,lo-e25:hi-e25]
def val(sc,s,lo,hi): return np.array((ff('oog_'+sc,s,lo,hi)*(ff('late_'+sc,s,lo,hi)+sg[:,None]-1)).T),np.array(ff('loss',s,lo,hi).T)
_r=pd.concat([pd.read_parquet('valid_pred2_y_oog_late.parquet',columns=['g','thour','p_full']),pd.read_parquet('test_pred2_y_oog_late.parquet',columns=['g','thour','p_full'])]); _r['i']=_r.g.map(gi); _r['h']=((_r.thour-pd.Timestamp(ep[e25])).dt.total_seconds()/3600).astype(int); RK=np.zeros(((E-e25)//4,NG)); RK[_r.h.values,_r.i.values]=_r.p_full.values; RK=np.repeat(RK,4,0)
def fields(sc,lo,hi):
    em_,lm=val(sc,'all',lo,hi); ec,lc=val(sc,'cal',lo,hi); p=RK[lo-e25:hi-e25]; return {'model':(em_,lm),'calendar':(ec,lc),'reactive':(np.where(Fr[:,lo:hi].T<=0,ec,-9.),lc),'earlier':(p,p*1e-3)}
net=lambda o:o[:,0].sum()-o[:,1].sum(); RULES=('model','calendar','reactive','earlier')
