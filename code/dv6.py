"""Rolling replay: every 15 min; a pump is in place 15 min after the decision, stays until it is used or recalled."""
import numpy as np, json
Z=np.load('dv/const.npz',allow_pickle=True); sg,dl=Z['sg'],Z['dl']; D=np.load('dv/dist.npy'); NG=101; Y=np.load('dv/y15.npz'); ep=Y['ep']; E=len(ep); e25=int(np.searchsorted(ep,np.datetime64('2025-01-01'))); eT=int(np.searchsorted(ep,np.datetime64('2025-07-01'))); EV=np.load('dv/events.npz')
OT=[EV[f'o{i}'] for i in range(NG)]; OL=[EV[f'l{i}'] for i in range(NG)]; ST=[EV[f's{i}'] for i in range(NG)]; Fr=Y['F']; Cp=Y['cap']
pr={(t,s):np.load(f'dv/p15_{t}_{s}.npy',mmap_mode='r') for t in('oog','late','loss') for s in('cal','all')}
def score(s,lo,hi): a,b=lo-e25,hi-e25; e=(pr['oog',s][:,a:b]*(pr['late',s][:,a:b]+sg[:,None]-1)).T; l=(pr['loss',s][:,a:b]*dl[:,None]).T; return np.array(e),np.array(l)
NB=[np.where((D[i]<=8)&(np.arange(NG)!=i))[0] for i in range(NG)]
def run(e,l,lo,hi,K,new,keep,back=45,maxk=None,tau=15,own=False,G=None,Sg=None,every=1,wkout=False):
    sv=sg if Sg is None else Sg; act={}; away={}; rec=[]   # act: receiver -> (donor,start)
    done=np.zeros((hi-lo,3)); trips=0
    def close(r,end,h,used):
        nonlocal trips
        j,s=act.pop(r); fin=end+(back if used else 0); a,b=np.searchsorted(ST[j],[s,fin]); done[h,1]+=(b-a)*dl[j]; done[h,2]+=(end-s)/60; away[j]=fin; trips+=1
    for h in range(hi-lo):
        t=(lo+h)*15
        for r in list(act):          # calls since the last epoch
            j,s=act[r]; a=np.searchsorted(OT[r],max(s+tau,t-15)); 
            if a<len(OT[r]) and OT[r][a]<t: done[h,0]+=sv[r]-(1-OL[r][a]); close(r,OT[r][a],h,True)
        if h%every: continue
        for r in list(act):
            j,s=act[r]
            if e[h,r]-l[h,j]<keep or (Cp[j,lo+h]-1-0<=0): close(r,t,h,False)
        n=K-len(act)
        if n<=0: continue
        busyd={v[0] for v in act.values()}; el=(Cp[:,lo+h]>=2)&(Fr[:,lo+h]>=2)
        for r in np.argsort(-e[h])[:35]:
            if n==0 or e[h,r]<=new: break
            if r in act or r in busyd: continue
            c=[j for j in NB[r] if el[j] and j not in busyd and j not in act and away.get(j,0)<=t]
            if not c: continue
            j=c[int(np.argmin(l[h,c]))]
            if e[h,r]-l[h,j]<=new: continue
            act[r]=(j,t); busyd.add(j); n-=1
    for r in list(act): close(r,hi*15,hi-lo-1,False)
    return done,trips
def show(n,o):
    d,tr=o; g,l,m=d.sum(0); print(f'{n:46s} per1000h {1000*(g-l)/max(m,1):6.2f} net {g-l:7.1f} gain {g:7.1f} loss {l:6.1f} hours {m:8.0f} trips {tr}',flush=True)
