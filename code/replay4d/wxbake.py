import json, pandas as pd, numpy as np
PT='CNSEW'
for d in ('2026-06-23','2026-05-12','2022-07-19'):
    J=json.load(open(f'wx_{d}.raw')); D=json.load(open(f'site/d_{d}.json')); o={}; idx=pd.date_range(d,periods=25,freq='h')
    for p,j in zip(PT,J):
        h=pd.DataFrame(j['hourly']); h.index=pd.to_datetime(h.pop('time')).dt.tz_localize('UTC').dt.tz_convert('Europe/London').dt.tz_localize(None); r=h.precipitation.shift(-1).reindex(idx)  # preceding-hour sum -> hour in which it fell
        h=h.reindex(idx); a=np.array(D['wx'][p]); print(d,p,'temp diff',np.abs(h.temperature_2m.values-a[0]).max().round(2),'rain diff',np.nanmax(np.abs(r.values-a[1])).round(2),'rain max',np.nanmax(r))
        o[p]=dict(t=h.temperature_2m.tolist(),r=[None if x!=x else round(x,1) for x in r],c=h.cloud_cover.tolist(),ws=(h.wind_speed_10m/3.6).round(1).tolist(),wd=h.wind_direction_10m.tolist(),vis=[None if x!=x or x is None else float(x) for x in h.visibility.astype(float)])
    D['wx']=o; json.dump(D,open(f'site/d_{d}.json','w'),separators=(',',':'),ensure_ascii=False)
