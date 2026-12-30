"""Effort-matched comparisons (time-sharing between the two neighbouring settings of the comparator), sensitivity, ablation."""
from sim10test import *
import pickle; RR=pickle.load(open('dv/runs10.pkl','rb')); Q={}
def match(a,L):
    h=a[:,2].sum(); L=sorted(L,key=lambda o:o[:,2].sum()); L=[np.zeros_like(a)]+L; u=[o for o in L if o[:,2].sum()<=h]; v=[o for o in L if o[:,2].sum()>h]
    if not v: return u[-1],True
    x,y=u[-1],v[0]; w=(h-x[:,2].sum())/(y[:,2].sum()-x[:,2].sum()); return x*(1-w)+y*w,False
def uniq(sc,n):
    s={};
    for k,o in RR.items():
        if k[0]==sc and k[1]==n: s[round(o[:,2].sum(),3)]=o
    return list(s.values())
for sc in OKS:
    for t in(1.,2.,3.,4.,6.):
        a=RR[sc,'model',t]; ln=f'{sc} t{t:.0f} {net(a):.0f}@{a[:,2].sum()/HH:.2f}'
        for n in RULES[1:]:
            b,sh=match(a,uniq(sc,n)); D_=diff(a,b); Q[f'{sc}|{t:.0f}|{n}']=dict(net=net(b),diff=D_,short=sh); ln+=f' | {n} {net(b):.0f} {D_[0]:.0f} [{D_[1]:.0f},{D_[2]:.0f}]{"*" if sh else ""}'
        print(ln,flush=True)
print('--- sensitivity (primary settings, budget 3)')
Fd={'all':fields('all',lo,hi)}; pr={n:sorted({(v[2],v[3]) for v in par[f'all|{n}'].values()}) for n in RULES}; pm=tuple(par['all|model']['3.0'][2:4])
V={'main':{}, 'tau30':dict(tau=30),'any_km':dict(km=99),'late_only':dict(CR=cred('all',late=True)),'within':dict(CR=cred('all',val=pw)),'second':dict(LS=with_second()),'cap5':dict(K=5)}
for vn,kw in V.items():
    kw={'CR':CRS['all'],'K':10,**kw}; K=kw.pop('K'); go=lambda n,p:run(*Fd['all'][n],lo,hi,K,*p,**kw)[0]
    a=go('model',pm); r=dict(model=summ(a)); ln=f'{vn} {net(a):.0f}@{a[:,2].sum()/HH:.2f} per {1000*net(a)/a[:,2].sum():.1f}'
    for n in RULES[1:]:
        b,sh=match(a,[go(n,p) for p in pr[n]]); r[n]=dict(net=net(b),per1000=1000*net(b)/b[:,2].sum(),diff=diff(a,b)); ln+=f' | {n} {net(b):.0f} d {r[n]["diff"][0]:.0f} [{r[n]["diff"][1]:.0f},{r[n]["diff"][2]:.0f}]'
    Q['sens|'+vn]=r; print(ln,flush=True)
e,l=Fd['all']['model']
for lag in(1,2,4):
    e2,l2=val('all','all',lo-lag,hi-lag); a=run(e2,l2,lo,hi,10,*pm,CRS['all'])[0]; Q[f'lag{lag*15}']=summ(a); print('scores old',lag*15,round(net(a)),a[:,2].sum()/HH)
a=run(e,l,lo,hi,3,-9,-9,CRS['all'])[0]; Q['always3']=summ(a); print('always three',net(a),a[:,2].sum()/HH)
p=Fd['all']['earlier']; a=run(*p,lo,hi,3,-9,-9,CRS['all'])[0]; Q['always3_earlier']=summ(a); print('always three earlier',net(a))
rng=np.random.default_rng(7); v=[]
for s in range(10): r=np.repeat(rng.random((len(e)//4+1,NG)),4,0)[:len(e)]; o=run(r,np.zeros_like(l),lo,hi,3,-9,-9,CRS['all'])[0]; v.append(1000*net(o)/o[:,2].sum())
Q['random']=[float(np.mean(v)),float(np.std(v))]; print('random per1000',Q['random'])
o=RR['all','model',3.]; hr=pd.DatetimeIndex(ep[lo:hi]).hour; Q['standby_by_hour']=[float(o[hr==h,2].sum()/((hr==h).sum()/4)) for h in range(24)]; print(np.round(Q['standby_by_hour'],1))
cr={k:cred(k) for k in OKS}; G={k:run(e,l,lo,hi,10,*pm,cr[k])[0][:,0].sum() for k in OKS}; Q['gain_split']={k:float(v) for k,v in G.items()}; print(G)
json.dump(Q,open('res3_sim10b.json','w'),indent=1,default=float)
