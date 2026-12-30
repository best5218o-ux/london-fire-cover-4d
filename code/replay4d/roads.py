import duckdb, numpy as np, pandas as pd, shapely, pickle, time
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
SP={'motorway':90,'trunk':62,'primary':50,'secondary':46,'tertiary':42,'unclassified':34,'residential':30,'living_street':18,'service':15}
c=duckdb.connect(); c.execute("LOAD spatial"); t0=time.time()
q=c.execute(f"SELECT class k, names.primary nm, list_transform(connectors, lambda x: x.connector_id) ids, list_transform(connectors, lambda x: x.at) ats, ST_AsWKB(geometry) g FROM 'seg.parquet' WHERE subtype='road' AND class IN {tuple(SP)}").df()
print(len(q)); print(q.k.value_counts())
g=shapely.from_wkb(q.g.map(bytes).values); tr=Transformer.from_crs(4326,27700,always_xy=True)
xy,ix=shapely.get_coordinates(g,return_index=True); X,Y=tr.transform(xy[:,0],xy[:,1]); g=shapely.linestrings(np.c_[X,Y]-[530000,180000],indices=ix)
node={}; E=[]; geo=[]; nid=lambda s: node.setdefault(s,len(node)); pos={}
L=shapely.length(g)
for k,ids,ats,ln,l in zip(q.k,q.ids,q.ats,g,L):
    co=shapely.get_coordinates(ln); d=np.r_[0,np.cumsum(np.hypot(*np.diff(co,axis=0).T))]; o=np.argsort(ats)
    # Overture 'at' is geodesic fraction: use fraction of length
    for a,b in zip(o[:-1],o[1:]):
        s,e=ats[a]*l,ats[b]*l
        if e-s<.05: 
            u,v=nid(ids[a]),nid(ids[b]); pos.setdefault(u,(np.interp(s,d,co[:,0]),np.interp(s,d,co[:,1]))); pos.setdefault(v,pos[u]); E.append((u,v,.05,k)); geo.append(np.array([pos[u],pos[v]],'f4')); continue
        m=(d>s+.05)&(d<e-.05); p=np.r_[[[np.interp(s,d,co[:,0]),np.interp(s,d,co[:,1])]],co[m],[[np.interp(e,d,co[:,0]),np.interp(e,d,co[:,1])]]].astype('f4')
        u,v=nid(ids[a]),nid(ids[b]); pos.setdefault(u,tuple(p[0])); pos.setdefault(v,tuple(p[-1])); E.append((u,v,e-s,k)); geo.append(p)
E=pd.DataFrame(E,columns=['u','v','l','k']); E['w']=E.l/(E.k.map(SP)/3.6); N=len(node); P=np.array([pos[i] for i in range(N)],'f4')
n,lab=connected_components(coo_matrix((np.ones(len(E)),(E.u,E.v)),shape=(N,N)),directed=False); big=np.bincount(lab).argmax(); print('nodes',N,'edges',len(E),'main comp',(lab==big).mean())
pickle.dump(dict(E=E,geo=geo,P=P,ok=lab==big),open('graph.pkl','wb')); print(time.time()-t0)
