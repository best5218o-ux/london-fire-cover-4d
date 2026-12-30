import duckdb, numpy as np, pandas as pd, shapely, struct, os, json, gzip, time, shutil
from pyproj import Transformer
c=duckdb.connect(); c.execute("LOAD spatial"); t0=time.time()
q=c.execute("SELECT height h, num_floors f, class k, subtype s, ST_AsWKB(geometry) g FROM 'bld.parquet' WHERE coalesce(is_underground,false)=false").df()
print(len(q),'height',q.h.notna().mean(),'floors only',(q.h.isna()&q.f.notna()).mean())
g=shapely.from_wkb(q.g.map(bytes).values); del q['g']; tr=Transformer.from_crs(4326,27700,always_xy=True)
g=shapely.transform(g,lambda a: np.c_[tr.transform(a[:,0],a[:,1])]-[530000,180000]); A=shapely.area(g); print('area',time.time()-t0)
h=q.h.fillna(q.f*3.2).astype(float); miss=h.isna(); h=h.where(~miss,np.clip(5.5+np.sqrt(A)*.18,4,11)); q['h']=np.clip(h,2.5,330); q['a']=A
keep=(A>=18); R=shapely.oriented_envelope(g); co=shapely.get_coordinates(shapely.get_exterior_ring(R)).reshape(-1,5,2) if (shapely.get_num_coordinates(R)==5).all() else None
print('obb',co is not None,time.time()-t0)
e1=co[:,1]-co[:,0]; e2=co[:,2]-co[:,1]; w=np.hypot(*e1.T); d=np.hypot(*e2.T); ang=np.arctan2(e1[:,1],e1[:,0])%np.pi; cen=co[:,:4].mean(1); fill=A/np.maximum(w*d,1)
poly=keep&(((A>500)&(fill<.86))|((A>250)&(fill<.93)&(q.h>25)))
kind=q.s.map({'residential':1,'commercial':2,'industrial':3,'education':4,'medical':5,'civic':6,'religious':7,'transportation':8}).fillna(0).astype(int).values
# shrink box to real floor area when the outline is irregular
sc=np.sqrt(np.clip(fill,.45,1)); w*=sc; d*=sc
out='site/b'; shutil.rmtree(out,ignore_errors=True); os.makedirs(out); CS=2000
ci=np.floor(cen/CS).astype(int); idx={}; order=np.lexsort((ci[:,1],ci[:,0])); H=q.h.values; st=dict(boxes=0,polys=0,bytes=0)
key=ci[:,0]*1000+ci[:,1]; 
for k in np.unique(key[keep]):
    ii=np.where((key==k)&keep)[0]; cx,cy=ci[ii[0]]; bx=ii[~poly[ii]]; pl=ii[poly[ii]]
    b=np.zeros(len(bx),dtype=[('x','<u2'),('y','<u2'),('w','<u2'),('d','<u2'),('h','<u2'),('a','u1'),('k','u1')]); L=cen[bx]-[cx*CS,cy*CS]
    b['x']=np.clip(L[:,0]/CS*65535,0,65535);b['y']=np.clip(L[:,1]/CS*65535,0,65535);b['w']=np.minimum(w[bx]*20,65535);b['d']=np.minimum(d[bx]*20,65535);b['h']=np.minimum(H[bx]*20,65535);b['a']=np.round(ang[bx]/np.pi*255);b['k']=kind[bx]
    P=[]; 
    for i in pl:
        gg=g[i]; gg=max(shapely.get_parts(gg),key=lambda z:z.area) if gg.geom_type!='Polygon' else gg; gg=shapely.simplify(gg,.8); r=np.asarray(gg.exterior.coords)[:-1]
        if len(r)>250: r=np.asarray(shapely.simplify(gg,3).exterior.coords)[:-1]
        if shapely.is_ccw(gg.exterior)==False: r=r[::-1]
        v=np.round((r-[cx*CS,cy*CS])*10).astype('<i4'); P.append(struct.pack('<HBB',int(min(H[i]*20,65535)),min(len(r),255),kind[i])+np.clip(v[:255],-32000,32000).astype('<i2').tobytes())
    raw=struct.pack('<II',len(bx),len(P))+b.tobytes()+b''.join(P); z=gzip.compress(raw,9); open(f'{out}/{cx}_{cy}.bin','wb').write(z); idx[f'{cx}_{cy}']=len(bx)+len(P); st['boxes']+=len(bx); st['polys']+=len(P); st['bytes']+=len(z)
# citywide tall set
t=np.where(keep&(H>=28))[0]; tall=np.c_[cen[t],w[t],d[t],H[t],ang[t]].round(1); print('tall',len(t)); json.dump(tall.tolist(),open('site/tall.json','w'),separators=(',',':'))
json.dump(idx,open('site/cells.json','w'),separators=(',',':')); st['height_known']=round(float(1-miss[keep].mean()),3); st['n']=int(keep.sum()); json.dump(st,open('bstat.json','w')); print(st,time.time()-t0)
