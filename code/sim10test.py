exec(open('sim10.py').read()); par=json.load(open('dv/par10.json')); lo,hi=eT,E; HH=(hi-lo)/4; W=np.array(pd.factorize(pd.DatetimeIndex(ep[lo:hi]).to_period('W'))[0]); nW=W.max()+1; dr=np.random.default_rng(1).integers(0,nW,(2000,nW)); wk=lambda o:np.stack([np.bincount(W,o[:,c],nW) for c in range(3)],1)
te=d[(d.t_call>=pd.Timestamp(ep[lo]))&d.late6.notna()]; LT=int(te.late6.sum()); LO=int((te.late6*te.out_of_ground).sum()); pc=lambda v:[float(z) for z in np.percentile(v,[2.5,97.5])]
def summ(o,s=None):
    q=wk(o); bn=(q[:,0]-q[:,1])[dr].sum(1); r=dict(net=net(o),net_ci=pc(bn),gain=o[:,0].sum(),loss=o[:,1].sum(),mean=o[:,2].sum()/HH,per1000=1000*net(o)/o[:,2].sum(),per_ci=pc(1000*bn/q[:,2][dr].sum(1)),pct_all=100*net(o)/LT,pct_oog=100*net(o)/LO,pct_oog_ci=[100*z/LO for z in pc(bn)])
    if s: c=s['conc']; r.update(trips_h=s['trips']/HH,used=s['used'],void=s['void'],zero=float((c==0).mean()),at_cap=float((c==10).mean()),mx=int(c.max()))
    return r
def diff(a,b): x,y=wk(a),wk(b); f=(x[:,0]-x[:,1])-(y[:,0]-y[:,1]); return [float(f.sum())]+pc(f[dr].sum(1))
if __name__=='__main__':
    R=dict(late_all=LT,late_oog=LO); T={}
    for sc in OKS:
        F=fields(sc,lo,hi)
        for n in RULES:
            seen={}
            for t,v in par[f'{sc}|{n}'].items():
                k=(v[2],v[3])
                if k not in seen: seen[k]=run(*F[n],lo,hi,10,*k,CRS[sc])
                T[sc,n,float(t)]=seen[k]; R[f'{sc}|{n}|{t}']=summ(*seen[k])
        for t in (1.,2.,3.,4.,6.):
            a=T[sc,'model',t][0]; h=a[:,2].sum(); ln=f'{sc} t{t:.0f} model {net(a):.0f}@{h/HH:.2f} ({1000*net(a)/h:.1f})'
            for n in RULES[1:]:
                c=sorted([(o[0][:,2].sum(),kk) for kk,o in T.items() if kk[0]==sc and kk[1]==n]); g=[z for z in c if z[0]>=h*.995]; kk=(g[0] if g else c[-1])[1]
                # best net among settings using no fewer pump-hours up to +15%, else nearest above
                o=T[kk][0]; D_=diff(a,o); R[f'match|{sc}|{t:.0f}|{n}']=dict(comparator=kk[2],mean=o[:,2].sum()/HH,net=net(o),diff=D_,short=not g); ln+=f' | {n} {net(o):.0f}@{o[:,2].sum()/HH:.2f} d {D_[0]:.0f} [{D_[1]:.0f},{D_[2]:.0f}]'
            print(ln,flush=True)
    json.dump(R,open('res3_sim10.json','w'),indent=1,default=float); import pickle; pickle.dump({k:v[0] for k,v in T.items()},open('dv/runs10.pkl','wb'))
