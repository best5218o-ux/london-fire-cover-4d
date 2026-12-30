"""Day files: value of a move for every ground and quarter hour, and the moves each rule makes (test-period run of sim10)."""
from sim10test import *
F=fields('all',lo,hi); MP={'P':'model','V':'reactive','K':'calendar'}; days=('2026-06-23','2026-05-12'); out={x:{} for x in days}
for c,n in MP.items():
    for b in(1,2,3,4):
        lg=[]; run(*F[n],lo,hi,10,*par[f'all|{n}'][f'{b}.0'][2:4],CRS['all'],log=lg)
        for x in days:
            m0=int((pd.Timestamp(x)-t0).total_seconds()/60); out[x].setdefault(c,{})[b]=[[int(j),int(r),int(s-m0),round(float(e_-m0),1),int(u),round(float(g),3),round(float(l),3)] for j,r,s,e_,u,g,l in lg if e_>m0 and s<m0+1440]
for x in days:
    p=f's4/site/d_{x}.json'; D_=json.load(open(p)); a=int(np.searchsorted(ep,np.datetime64(x)))-lo; D_['ai']=dict(Q=[[round(float(v),4) for v in r] for r in np.maximum(F['model'][0][a:a+96],0)],mv=out[x]); T_=json.dumps(D_,separators=(',',':'),ensure_ascii=False); open(p,'w').write(T_)
    for c in MP: print(x,c,{b:(len(v),round(sum(q[5]-q[6] for q in v if q[2]>=0),2),round(sum(q[3]-q[2] for q in v if q[2]>=0)/60,1)) for b,v in out[x][c].items()})
