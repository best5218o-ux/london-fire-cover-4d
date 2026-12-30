exec(open('sim10.py').read()); lo,hi=e25,eT; HH=(hi-lo)/4; out=json.load(open('dv/par10.json')) if len(sys.argv)>1 else {}
for sc in OKS:
    F=fields(sc,lo,hi)
    for n in (RULES if len(sys.argv)<2 else sys.argv[1:]):
        e,l=F[n]; v=e[e>-1].ravel(); hs=(e>-1).mean(); Q=np.quantile(v,1-np.array([.0003,.001,.002,.004,.007,.012,.02,.03,.045,.07,.1,.15,.22,.3,.45,.6])/hs) if n!='reactive' else np.quantile(v,[.0,.1,.2,.35,.5,.6,.7,.8,.88,.94,.98])
        R=[]
        for w in (np.unique(np.maximum(Q,0)) if n!='reactive' else np.r_[-1.,-.01,-.003,np.unique(np.maximum(Q,0))]):
            for q in (0.,.25,.5,.75,None):
                kp=-99. if q is None else (w*q if w>0 else (w-.002 if q==0. else (0. if q==.5 else -8.))); o,s=run(e,l,lo,hi,10,w,kp,CRS[sc]); R.append((round(o[:,2].sum()/HH,3),round(net(o),2),float(w),float(kp),s['trips']/HH))
        fr={}
        for t in np.arange(.5,8.01,.5):
            z=[a for a in R if a[0]<=t]
            if z: fr[str(t)]=max(z,key=lambda a:a[1])
        out[f'{sc}|{n}']=fr; print(sc,n,{k:(v[0],v[1]) for k,v in fr.items() if k in('1.0','2.0','3.0','4.0','6.0')},flush=True)
json.dump(out,open('dv/par10.json','w'),indent=1)
