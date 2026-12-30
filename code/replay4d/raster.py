"""Ground: Sentinel-2 L2A (2026-07-29) true colour mosaic + terrain (Mapzen/AWS terrarium) in BNG frame."""
import numpy as np, rasterio, cv2, urllib.request, concurrent.futures as cf, math, json
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
X0,Y0,X1,Y1=500000,152000,564000,206000   # BNG box
px=10; W=(X1-X0)//px; H=(Y1-Y0)//px; T=from_origin(X0,Y1,px,px); out=np.zeros((3,H,W),'uint8')
import os; os.environ.update(GDAL_HTTP_CAINFO=os.path.expanduser('~/.ccr/ca-bundle.crt'),CURL_CA_BUNDLE=os.path.expanduser('~/.ccr/ca-bundle.crt'),AWS_NO_SIGN_REQUEST='YES',GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR')
B='https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/%s/%s/%s/2026/7/S2B_%s_20260729_0_L2A/TCI.tif'
for t in ('30UXB','30UYB','31UCS','30UXC','30UYC','31UCT'):
    u=B%(t[:2],t[2],t[3:],t)
    try:
        with rasterio.open(f'tci/{t}.tif') as s:
            tmp=np.zeros_like(out); reproject(rasterio.band(s,[1,2,3]),tmp,dst_transform=T,dst_crs='EPSG:27700',resampling=Resampling.bilinear,src_nodata=0,dst_nodata=0)
            m=(tmp.max(0)>0)&(out.max(0)==0); out[:,m]=tmp[:,m]; print(t,m.mean(),flush=True)
    except Exception as e: print(t,'ERR',str(e)[:150])
print('filled',(out.max(0)>0).mean()); im=np.moveaxis(out,0,2)[:,:,::-1]; cv2.imwrite('s2.png',im)
