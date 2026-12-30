import numpy as np, cv2, math, subprocess, os
from pyproj import Transformer
z=11; tr=Transformer.from_crs(27700,4326,always_xy=True); W,H=640,540; X,Y=np.meshgrid(500000+50+100*np.arange(W),206000-50-100*np.arange(H)); lo,la=tr.transform(X,Y); n=2**z
fx=(lo+180)/360*n; fy=(1-np.arcsinh(np.tan(np.radians(la)))/np.pi)/2*n; x0,x1,y0,y1=int(fx.min()),int(fx.max()),int(fy.min()),int(fy.max()); print(x0,x1,y0,y1); os.makedirs('dem',exist_ok=True)
subprocess.run('curl -s --parallel '+' '.join(f'-o dem/{x}_{y}.png https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png' for x in range(x0,x1+1) for y in range(y0,y1+1)),shell=True)
M=np.zeros(((y1-y0+1)*256,(x1-x0+1)*256),'f4')
for x in range(x0,x1+1):
    for y in range(y0,y1+1): t=cv2.imread(f'dem/{x}_{y}.png').astype('f4'); M[(y-y0)*256:(y-y0+1)*256,(x-x0)*256:(x-x0+1)*256]=t[:,:,2]*256+t[:,:,1]+t[:,:,0]/256-32768
M=cv2.GaussianBlur(M,(0,0),1.2); e=cv2.remap(M,((fx-x0)*256-.5).astype('f4'),((fy-y0)*256-.5).astype('f4'),cv2.INTER_LINEAR); e=np.clip(e,0,400); print(e.min(),e.max(),np.median(e)); v=np.round(e*100).astype(int); cv2.imwrite('site/dem.png',np.dstack([np.zeros_like(v),v%256,v//256]).astype('uint8'))
im=cv2.imread('s2.png'); 
# water mask from Overture polygons, 20 m
import duckdb, shapely
c=duckdb.connect(); c.execute("LOAD spatial"); q=c.execute("SELECT ST_AsWKB(geometry) g FROM 'water.parquet' WHERE ST_GeometryType(geometry) IN ('POLYGON','MULTIPOLYGON') AND subtype NOT IN ('physical')").df(); g=shapely.from_wkb(q.g.map(bytes).values); f=Transformer.from_crs(4326,27700,always_xy=True); g=shapely.transform(g,lambda a:np.c_[f.transform(a[:,0],a[:,1])]); m=np.zeros((2700,3200),'uint8')
for p in shapely.get_parts(g):
    if p.area<1500: continue
    r=lambda k:np.round((np.asarray(k.coords)-[500000,206000])/[20,-20]*16).astype('i4'); cv2.fillPoly(m,[r(p.exterior)]+[r(k) for k in p.interiors],255,cv2.LINE_AA,4)
cv2.imwrite('site/water.png',m); print('water',(m>127).mean())
im=cv2.addWeighted(im,1.35,cv2.GaussianBlur(im,(0,0),2),-.35,4); 
for r in range(2):
    for k in range(2): cv2.imwrite(f'site/g{r}{k}.webp',cv2.resize(im[r*2700:(r+1)*2700,k*3200:(k+1)*3200],(3072,2592),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,72])
cv2.imwrite('site/g0.jpg',cv2.resize(im,(1600,1350),interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,78])
