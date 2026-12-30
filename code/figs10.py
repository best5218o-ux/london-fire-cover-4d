import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
R=json.load(open('res3_sim10.json')); K=json.load(open('res3_sim9rank.json')); C={'model':'#1f4e79','calendar':'#e08e0b','reactive':'#27ae60','earlier':'#8a8f94'}; L={'model':'full model','calendar':'calendar','reactive':'reactive','earlier':'risk ranking'}; M={'model':'o','calendar':'s','reactive':'^','earlier':'x'}
fig,ax=plt.subplots(1,2,figsize=(7.4,2.9))
for n in('model','calendar'):
    z=100*np.array(K[n]['dec']); ax[0].plot(z[:,0],z[:,1],M[n]+'-',color=C[n],label=L[n],ms=4,lw=1)
ax[0].plot([0,4.4],[0,4.4],':',color='k',lw=.8); ax[0].set_xlabel('predicted value of a move (%)'); ax[0].set_ylabel('realized value (%)'); ax[0].legend(frameon=False,fontsize=7.5); ax[0].set_title('(a) predicted and realized value, 20 equal groups',loc='left',fontsize=8.5)
f=['0.001','0.005','0.01','0.02','0.05']; x=np.arange(5)
for k,n in enumerate(('model','calendar')): ax[1].bar(x+(k-.5)*.36,[100*K[n][q][3] for q in f],.36,color=C[n],label=L[n])
ax[1].axhline(100*K['base'][2],color='k',ls=':',lw=.8); ax[1].set_xlim(-.5,5.3); ax[1].text(5.28,100*K['base'][2]+.2,'average',ha='right',fontsize=7); ax[1].set_xticks(x,['0.1','0.5','1','2','5']); ax[1].set_xlabel('highest-valued ground-quarters (%)'); ax[1].set_ylabel('late first arrival from\nelsewhere follows (%)'); ax[1].legend(frameon=False,fontsize=7.5); ax[1].set_title('(b) event rate among the highest-valued',loc='left',fontsize=8.5)
plt.tight_layout(); plt.savefig('fig3/fig3.png',dpi=1000); plt.close()
fig,ax=plt.subplots(1,2,figsize=(7.4,3.2))
def fr(sc,n):
    s={}
    for k,v in R.items():
        if k.startswith(f'{sc}|{n}|'): s[round(v['mean'],3)]=v
    k=sorted(s); return np.array(k),np.array([s[i]['pct_oog'] for i in k]),np.array([s[i]['pct_oog_ci'] for i in k])
for n in('model','calendar','earlier','reactive'):
    a,b,c=fr('all',n); ax[0].plot(np.r_[0,a],np.r_[0,b],M[n]+'-',color=C[n],label=L[n],ms=4,lw=1.1)
    if n in('model','calendar'): ax[0].fill_between(np.r_[0,a],np.r_[0,c[:,0]],np.r_[0,c[:,1]],color=C[n],alpha=.15,lw=0)
ax[0].set_xlabel('pumps on standby (mean over all hours)'); ax[0].set_ylabel('late arrivals from elsewhere\navoided, net (%)'); ax[0].legend(frameon=False,fontsize=7.5,loc='upper left'); ax[0].set_title('(a) main accounting',loc='left',fontsize=8.5); ax[0].set_xlim(0,8.6); ax[0].set_ylim(0,6.2)
for sc,ls,t in(('own','-','some or all own pumps committed'),('none','--','all own pumps committed')):
    for n in('model','reactive'):
        a,b,c=fr(sc,n); ax[1].plot(np.r_[0,a],np.r_[0,b],M[n]+ls,color=C[n],ms=4,lw=1.1,label=f'{L[n]}, {"some/all" if sc=="own" else "all"} committed')
ax[1].set_xlabel('pumps on standby (mean over all hours)'); ax[1].set_ylabel('late arrivals from elsewhere\navoided, net (%)'); ax[1].legend(frameon=False,fontsize=7,loc='lower right'); ax[1].set_title('(b) credit only if own pumps were committed',loc='left',fontsize=8.5); ax[1].set_xlim(0,8.6); ax[1].set_ylim(0,3.4)
plt.tight_layout(); plt.savefig('fig3/fig4.png',dpi=1000); plt.close()
