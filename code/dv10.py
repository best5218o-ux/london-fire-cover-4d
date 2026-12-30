exec(open('sim9.py').read()); lo,hi=eT,E; Q={}; O1=Y['T1'][:,lo:hi].T; L1=Y['TL'][:,lo:hi].T; g=np.where(O1==1,sg[None]-(1-L1),0)
FVx=fields(lo,hi)
from sklearn.metrics import roc_auc_score as auc
for n in('model','calendar'):
    e=FVx[n][0].ravel(); o=np.argsort(-e); r={}
    for f in(.001,.005,.01,.02,.05): k=o[:int(f*len(o))]; r[f]=[round(float(e[k].mean()),4),round(float(g.ravel()[k].mean()),4),round(float(O1.ravel()[k].mean()),4),round(float((O1*L1).ravel()[k].mean()),4)]
    r['dec']=[[round(float(e[k].mean()),4),round(float(g.ravel()[k].mean()),4)] for k in np.array_split(o[::-1],20)]
    r['auc_lateoog']=round(auc((O1*L1).ravel(),e),4); Q[n]=r; print(n,json.dumps(r))
print('base',g.mean(),O1.mean(),(O1*L1).mean()); Q['base']=[float(g.mean()),float(O1.mean()),float((O1*L1).mean())]
json.dump(Q,open('res3_sim9rank.json','w'),indent=1)
