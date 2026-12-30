import numpy as np, lightgbm as lgb, json, gc, sys
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap
names=json.load(open('dv/names.json')); M=np.load('dv/X15.npy',mmap_mode='r'); Y=np.load('dv/y15.npz'); ep=Y['ep']; E=len(ep); NG=101; e25=np.searchsorted(ep,np.datetime64('2025-01-01')); eT=np.searchsorted(ep,np.datetime64('2025-07-01'))
rng=np.random.default_rng(3); nh=e25//4
CAL=['gid','tod','dow','month']; ALL=[n for n in names if not n.startswith('wf_')]
def rows(lo,hi,frac):
    k=[]; 
    for g in range(NG):
        s=np.arange(lo,hi,4); k.append(g*E+s+rng.integers(0,4,len(s)))
    k=np.concatenate(k); return k if frac==1 else np.sort(rng.choice(k,int(frac*len(k)),False))
rt=rows(0,e25,1); rv=rows(e25,eT,1); XT=M[rt]; XV=M[rv]; T1=Y['T1'].ravel(); TL=Y['TL'].ravel(); TN=Y['TN'].ravel(); capv=Y['cap'].ravel()
base=dict(learning_rate=.04,num_leaves=31,min_data_in_leaf=800,feature_fraction=.7,bagging_fraction=.8,bagging_freq=1,lambda_l2=5.,verbose=-1,num_threads=2,seed=1); out={}
tgt={'oog':(T1,None,'binary'),'late':(TL,T1==1,'binary'),'loss':(TN,capv>=2,'poisson')}
for sn,cols in(('cal',CAL),('all',ALL)):
    ci=[names.index(c) for c in cols]
    for tn,(y,mk,ob) in tgt.items():
        a=np.ones(len(rt),bool) if mk is None else mk[rt]; b=np.ones(len(rv),bool) if mk is None else mk[rv]
        Dt=lgb.Dataset(XT[a][:,ci],y[rt][a],feature_name=cols,categorical_feature=['gid']); Dv=lgb.Dataset(XV[b][:,ci],y[rv][b],reference=Dt,feature_name=cols,categorical_feature=['gid'])
        m=lgb.train({**base,'objective':ob},Dt,1200,valid_sets=[Dv],callbacks=[lgb.early_stopping(50,verbose=False)]); del Dt,Dv; gc.collect()
        p=np.zeros((NG,E-e25),np.float32)
        for g in range(NG): p[g]=m.predict(M[g*E+e25:(g+1)*E][:,ci])
        np.save(f'dv/p15_{tn}_{sn}.npy',p); r={}
        for nm,lo,hi in(('va',0,eT-e25),('te',eT-e25,E-e25)):
            yy=y.reshape(NG,E)[:,e25+lo:e25+hi].ravel(); pp=p[:,lo:hi].ravel(); s=np.ones(len(yy),bool) if mk is None else mk.reshape(NG,E)[:,e25+lo:e25+hi].ravel()
            r[nm]=[round(auc(yy[s]>0,pp[s]),4),round(ap(yy[s]>0,pp[s]),4)]
        out[f'{tn}_{sn}']=dict(it=m.best_iteration,**r); print(tn,sn,out[f'{tn}_{sn}'],flush=True)
        if sn=='all': print(sorted(zip(m.feature_importance('gain').round(),cols),reverse=True)[:12],flush=True)
json.dump(out,open('dv/fit15.json','w'),indent=1)
