import numpy as np, pandas as pd, pickle, json, re, cv2, os, urllib.request, time
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
b2=open('../build2.py').read(); b2=b2[:b2.index("# city-wide committed pumps")]; exec(b2)   # same cleaning as the paper: UTC to London time, home station, end time
i2=pd.read_parquet('../inc2.parquet',columns=['IncidentNumber','t_call','IncidentGroup','StopCodeDescription','SpecialServiceType','PropertyCategory','PropertyType','Easting_m','Northing_m','Easting_rounded','Northing_rounded','IncidentStationGround','att','late6','out_of_ground','oog_class','IncGeo_BoroughName','PumpCount','FirstPumpArriving_DeployedFromStation','city_load'])
R=json.load(open('../site/data/replay.json')); GN=[g['name'] for g in R['grounds']]
S=pd.read_csv('stations.csv'); nrm=lambda s: re.sub(r'[^a-z]','',str(s).lower()); S['k']=S['name'].map(nrm)
names=[]; 
for g in GN: names.append(nrm(g))
extra=[k for k in S.k if k not in names]; print('stations not in model grounds',extra); allk=names+extra; print('missing coords',[k for k in names if k not in set(S.k)])
S=S.set_index('k').loc[allk].reset_index(); SI={k:i for i,k in enumerate(allk)}
G=pickle.load(open('graph.pkl','rb')); E=G['E']; P=G['P'].astype(float); N=len(P); ok=np.where(G['ok'])[0]
drive=E.k!='service'; tree=cKDTree(P[ok])
u=np.r_[E.u,E.v]; v=np.r_[E.v,E.u]; w=np.r_[E.w,E.w]; eid=np.r_[np.arange(len(E)),np.arange(len(E))]
o=np.lexsort((w,v,u)); u,v,w,eid=u[o],v[o],w[o],eid[o]; f=np.r_[True,(u[1:]!=u[:-1])|(v[1:]!=v[:-1])]; u,v,w,eid=u[f],v[f],w[f],eid[f]
M=coo_matrix((w,(u,v)),shape=(N,N)).tocsr(); ekey={}; key=u.astype(np.int64)*N+v
def edge(a,b): j=np.searchsorted(key,np.int64(a)*N+b); return eid[j]
sn=ok[tree.query(S[['e','nn']].values-[530000,180000])[1]]; t0=time.time()
D,PR=dijkstra(M,indices=sn,return_predecessors=True); print('dijkstra',time.time()-t0)
def rdp(p,eps):
    import shapely; return np.asarray(shapely.simplify(shapely.LineString(p),eps).coords)
def route(s,n):
    path=[n]; 
    while path[-1]!=sn[s]:
        q=PR[s,path[-1]]; 
        if q<0: return None
        path.append(q)
    path=path[::-1]; pts=[P[path[0]][None]]
    for a,b in zip(path[:-1],path[1:]):
        e=edge(a,b); g=G['geo'][e]; pts.append(g[1:] if E.u.values[e]==a else g[::-1][1:])
    return np.concatenate(pts)
sec=lambda t,d0: int(round((t-d0).total_seconds())) if pd.notna(t) else None
short=lambda r: (r.StopCodeDescription if r.StopCodeDescription!='Special Service' else r.SpecialServiceType)
pts_en={'C':(529000,180500),'N':(529000,193000),'S':(529000,168000),'E':(543000,182000),'W':(512000,179500)}
wx=pd.read_parquet('../raw/weather_local_aligned.parquet')
chk={}
for day in ('2026-06-23','2026-05-12','2022-07-19'):
    d0=pd.Timestamp(day); d1=d0+pd.Timedelta(days=1)
    a=i2[(i2.t_call>=d0-pd.Timedelta(hours=6))&(i2.t_call<d1)].sort_values('t_call'); mm=m[(m.DateAndTimeMobilised<d1)&(m.t_end>d0)]
    a=a[(a.t_call>=d0)|a.IncidentNumber.isin(mm.IncidentNumber)].reset_index(drop=True); ix={n:i for i,n in enumerate(a.IncidentNumber)}
    x=a.Easting_m.fillna(a.Easting_rounded).values-530000.; y=a.Northing_m.fillna(a.Northing_rounded).values-180000.; exact=a.Easting_m.notna().astype(int).values
    dn,nn=tree.query(np.c_[x,y]); nn=ok[nn]
    inc=[]; types=sorted(set(map(str,[short(r) for r in a.itertuples()]))); bor=sorted(set(a.IncGeo_BoroughName.astype(str)))
    for i,r in enumerate(a.itertuples()):
        inc.append([sec(r.t_call,d0),round(x[i],1),round(y[i],1),{'Fire':0,'False Alarm':1,'Special Service':2}.get(r.IncidentGroup,3),types.index(str(short(r))),bor.index(str(r.IncGeo_BoroughName)),SI.get(nrm(r.IncidentStationGround),-1),None if pd.isna(r.att) else int(r.att),SI.get(nrm(r.FirstPumpArriving_DeployedFromStation),-1) if pd.notna(r.att) else -1,int(exact[i]),{'in_ground':0,'A_all_own_committed':1,'B_some_committed':2,'C_none_committed':3}[r.oog_class],int(r.PumpCount) if pd.notna(r.PumpCount) else 0])
    routes=[]; ri={}; mob=[]; lost=0; ratio=[]
    for r in mm.itertuples():
        if r.IncidentNumber not in ix: lost+=1; continue
        i=ix[r.IncidentNumber]; s=SI.get(nrm(r.DeployedFromStation_Name),-1); h=SI.get(nrm(r.home),-1); rk=-1
        if s>=0:
            if (s,i) not in ri:
                p=route(s,nn[i])
                if p is None: ri[s,i]=-1
                else:
                    p=np.r_[p,[[x[i],y[i]]]]; q=rdp(p,6); ln=np.hypot(*np.diff(p,axis=0).T).sum(); ri[s,i]=len(routes); qi=np.round(q/2).astype(int); routes.append([int(ln)]+qi[0].tolist()+np.diff(qi,axis=0).ravel().tolist())
            rk=ri[s,i]
            if rk>=0 and pd.notna(r.TravelTimeSeconds) and r.TravelTimeSeconds>30: ratio.append(routes[rk][0]/r.TravelTimeSeconds*3.6)
        mobile=r.DateAndTimeMobilised+pd.Timedelta(seconds=r.TurnoutTimeSeconds if pd.notna(r.TurnoutTimeSeconds) else 60)
        mob.append([i,r.Resource_Code,h,s,int(r.DeployedFromLocation!='Home Station'),sec(r.DateAndTimeMobilised,d0),sec(mobile,d0),sec(r.DateAndTimeArrived,d0),sec(r.DateAndTimeLeft,d0),sec(r.t_end,d0),rk,int(r.PumpOrder) if pd.notna(r.PumpOrder) else 0])
    w5=wx[(wx.time>=d0)&(wx.time<=d1)]; W={p:[w5[w5.pt==p].sort_values('time')[c].round(1).tolist() for c in ('temperature_2m','precipitation')] for p in pts_en}
    caps=cap[cap.CalYear==d0.year].set_index('home').cap; cp=[int(caps.get(n,1)) for n in S['name']]
    PL=pd.read_parquet('../city_load2_min.parquet').city_load.loc[day:].iloc[:1441].astype(int).tolist()
    out=dict(pl=PL,day=day,types=types,boroughs=bor,inc=inc,mob=mob,routes=routes,wx=W,cap=cp)
    hs=[i for i,h in enumerate(R['hours']) if h.startswith(day)]
    if hs:
        import base64; ng=len(GN); g=lambda k,t,c: (np.frombuffer(base64.b64decode(R[k]),t).reshape(-1,ng)[hs]/c)
        sub=lambda k: [[h-hs[0],q,v_] for h,q,v_ in R[k] if hs[0]<=h<=hs[-1]]
        out['ai']=dict(P=np.round(g('P','<u2',10000),4).tolist(),K=np.round(g('K','<u2',10000),4).tolist(),C=np.round(g('C','<u2',10000),4).tolist(),F=g('F','u1',1).astype(int).tolist(),L=g('L','u1',1).astype(int).tolist(),gain=sub('gain'),pen=sub('pen'))
    json.dump(out,open(f'site/d_{day}.json','w'),separators=(',',':'),ensure_ascii=False,default=float)
    e=a[a.t_call>=d0]; print(day,'inc',len(e),'late%',round(e.late6.mean()*100,1),'mob',len(mob),'lost',lost,'routes',len(routes),'km/h median',np.median(ratio).round(1),np.percentile(ratio,[5,95]).round(1),'max load',int(e.city_load.max()),os.path.getsize(f'site/d_{day}.json')//1000,'KB', 'hours AI',len(hs))
st=[[n,round(e-530000),round(nn_-180000),int(es)] for n,e,nn_,es in zip(S['name'],S.e,S.nn,S.est)]
json.dump(dict(stations=st,ng=len(GN),near=R['near'],cen=None),open('site/stations.json','w'),separators=(',',':'),ensure_ascii=False)
# ground label map 50 m, from where LFB assigned 759k incidents
p=i2.dropna(subset=['Easting_rounded']); p=p.assign(g=p.IncidentStationGround.map(nrm).map(SI)); p=p[p.g.notna()&(p.Easting_rounded>500000)]
u_=p.groupby(['Easting_rounded','Northing_rounded']).g.agg(lambda s:s.value_counts().index[0]).reset_index(); T=cKDTree(u_[['Easting_rounded','Northing_rounded']].values)
W_,H_=1280,1080; X,Y=np.meshgrid(500000+25+50*np.arange(W_),206000-25-50*np.arange(H_)); q=np.c_[X.ravel(),Y.ravel()]; dd,jj=T.query(q,k=7,workers=2); lab=u_.g.values.astype(int)[jj]
maj=np.array([np.bincount(r,weights=1/(d_+60)).argmax() for r,d_ in zip(lab,dd)]); L=np.where(dd[:,0]<650,maj+1,0).reshape(H_,W_).astype('uint8'); L=cv2.medianBlur(L,5); cv2.imwrite('site/ground.png',L); print('grounds in map',len(np.unique(L))-1)
