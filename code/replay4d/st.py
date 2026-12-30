import duckdb, pandas as pd, numpy as np, re, glob, json
from pyproj import Transformer
c=duckdb.connect(); c.execute("LOAD spatial")
P=c.execute("""SELECT names.primary n, basic_category bc, confidence q, ST_X(ST_Centroid(geometry)) x, ST_Y(ST_Centroid(geometry)) y, addresses[1].postcode pc FROM 'place.parquet' WHERE (basic_category ILIKE '%fire%' OR taxonomy.primary ILIKE '%fire_%' OR names.primary ILIKE '%fire station%') """).df(); P['src']='place'
B=c.execute("""SELECT names.primary n, class bc, 1.0 q, ST_X(ST_Centroid(geometry)) x, ST_Y(ST_Centroid(geometry)) y, NULL pc FROM 'bld.parquet' WHERE class='fire_station' OR names.primary ILIKE '%fire station%'""").df(); B['src']='bld'
a=pd.concat([B,P]); tr=Transformer.from_crs(4326,27700,always_xy=True); a['e'],a['nn']=tr.transform(a.x.values,a.y.values); print(len(B),len(P)); print(B.n.isna().sum())
m=pd.concat([pd.read_csv(f,usecols=['DeployedFromStation_Code','DeployedFromStation_Name','DeployedFromLocation','PumpOrder','TravelTimeSeconds','IncidentNumber','Resource_Code'],dtype={'IncidentNumber':str}) for f in glob.glob('../raw/*Mobil*.csv')])
i=pd.read_parquet('../inc2.parquet',columns=['IncidentNumber','Easting_rounded','Northing_rounded']); 
m['k']=m.IncidentNumber.str.split('-').str[0].str.lstrip('0')+'-'+m.IncidentNumber.str.split('-').str[1]; i['k']=i.IncidentNumber.astype(str).str.split('-').str[0].str.lstrip('0')+'-'+i.IncidentNumber.astype(str).str.split('-').str[1].str.slice(0,8)
print(i.k.head(3).tolist(), m.k.head(3).tolist())
z=m[m.DeployedFromLocation.eq('Home Station')].merge(i,on='k'); print(len(z))
z=z[(z.TravelTimeSeconds>20)&(z.TravelTimeSeconds<=90)]
r=[]
for (nm,cd),g in z.groupby(['DeployedFromStation_Name','DeployedFromStation_Code']):
    if len(g)<30: continue
    e,n=g.Easting_rounded.median(),g.Northing_rounded.median()   # calls within 90 s of travel centre on the station
    a['d']=np.hypot(a.e-e,a.nn-n); key=re.sub(r'[^a-z]','',nm.lower())
    t=a.assign(nm_ok=a.n.fillna('').str.lower().str.replace(r'[^a-z]','',regex=True).str.contains(key)); s=t[t.nm_ok&(t.d<2500)].sort_values(['src','d']); 
    if len(s): b=s.iloc[0]; how='name'
    else: b=t.sort_values('d').iloc[0]; how='near'
    r.append((nm,cd,len(g),round(e),round(n),how,b.src,b.n,round(b.e),round(b.nn),round(b.d)))
a.to_pickle('cand.pkl')
r=pd.DataFrame(r,columns='name code n me mn how src match e nn d'.split()); r.to_csv('stations_raw.csv',index=False)
print(len(r)); print(r[(r.how=='near')|(r.d>700)].to_string()); print(r.d.describe())
