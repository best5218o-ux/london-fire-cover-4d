import pandas as pd, numpy as np, lightgbm as lgb, json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
cols=['g','thour','gid','hour','dow','month','y_oog_late','c_n_l1','c_n_l3','c_late_l1','c_late_l3','busy','g_free','city_load_t','g_n_l1','g_n_l24','wf_temperature_2m','wf_precipitation']
P=pd.read_parquet('panel2.parquet',columns=cols)
tr=(P.thour<'2025-01-01').values; va=((P.thour>='2025-01-01')&(P.thour<'2025-07-01')).values; te=(P.thour>='2025-07-01').values
y=P.y_oog_late.values.astype(int)
P['doy']=P.thour.dt.dayofyear; P['tidx']=(P.thour-P.thour.min()).dt.days/365.0
params=dict(objective='binary',learning_rate=0.05,num_leaves=63,min_data_in_leaf=500,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1,num_threads=2,seed=1)
def fit(c):
    b=lgb.train(params,lgb.Dataset(P.loc[tr,c],y[tr],categorical_feature=['gid']),2000,valid_sets=[lgb.Dataset(P.loc[va,c],y[va],categorical_feature=['gid'])],callbacks=[lgb.early_stopping(50,verbose=False)])
    return b.predict(P.loc[te,c],num_iteration=b.best_iteration)
CAL=['gid','hour','dow','month']
out={}; preds={}
for nm,c in {'cal_only':CAL,'cal+c_n_l1':CAL+['c_n_l1'],'cal+c_n_l1+busy':CAL+['c_n_l1','busy'],'cal+c_n_l1,l3,c_late_l3,busy':CAL+['c_n_l1','c_n_l3','c_late_l3','busy'],'cal+temp+c_n_l1+busy':CAL+['c_n_l1','busy','wf_temperature_2m']}.items():
    p=fit(c); preds[nm]=p; yt=y[te]
    out[nm]=dict(auc=round(roc_auc_score(yt,p),4),ap=round(average_precision_score(yt,p),4),brier=round(brier_score_loss(yt,p),5))
    print(nm,out[nm],flush=True)
T=pd.read_parquet('test_pred2_y_oog_late.parquet',columns=['g','thour','y','p_full','p_clim','p_lr4'])
Q=P.loc[te,['g','thour']].reset_index(drop=True)
for k,v in preds.items(): Q['p_'+k]=v
T=T.merge(Q,on=['g','thour']); print('merged',len(T))
# bootstrap full - best simple
wk=pd.factorize(T.thour.dt.to_period('W'))[0]; ix=pd.Series(np.arange(len(T))).groupby(wk).indices; W=list(ix); rng=np.random.default_rng(1)
bs=[]
for _ in range(0):
    r=np.concatenate([ix[w] for w in rng.choice(W,len(W))]); yt=T.y.values[r]
    bs.append(roc_auc_score(yt,T.p_full.values[r])-roc_auc_score(yt,T['p_cal+c_n_l1+busy'].values[r]))

T[['g','thour']+[c for c in T.columns if c.startswith('p_cal')]].to_parquet('rv/basepred.parquet')
json.dump(out,open('rv/base.json','w'),indent=1)
