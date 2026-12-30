s=open('sim5.py').read();exec(s[:s.index('# triggers matched')])
import json;J=json.load(open('s4/par_js.json'));hh=pd.DatetimeIndex(hours);mx=0
print(hh[:3], T.thour.dtype)
for d,o in J.items():
    a=pd.Timestamp(d)
    hs=np.where((hh>=a)&(hh<a+pd.Timedelta('1D')))[0]
    for k,v in o.items():
        r=simulate(S[{'P':'full','V':'reactive','K':'calendar_gbm'}[k[0]]],int(k[1]),G0,P0,hs=hs).sum(0); mx=max(mx,abs(r-np.array(v)).max())
        if k[1]=='3' or abs(r-np.array(v)).max()>.02: print(d,k,r.round(3),np.round(v,3))
print('max diff',mx)
