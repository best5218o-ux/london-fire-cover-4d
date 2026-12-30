"""FE and mediation re-estimated with ERA5 (0.25 deg) in place of the IFS 9 km analysis; also heatwave-day definition."""
import pandas as pd, numpy as np, json, pyfixest as pf
e = pd.read_parquet('raw/weather_era5.parquet').sort_values(['pt', 'time'])
e['precipitation'] = e.groupby('pt').precipitation.shift(-1)
e['time'] = e.time.dt.tz_localize('UTC').dt.tz_convert('Europe/London').dt.tz_localize(None)
e = e.groupby(['pt', 'time'])[['temperature_2m', 'precipitation']].mean().reset_index()
d = pd.read_parquet('inc2.parquet'); d = d[d.att.notna()].copy()
print([c for c in d.columns if c in ('pt', 'thour')])
d['time'] = d.t_call.dt.floor('h')
d = d.drop(columns=['temperature_2m', 'precipitation']).merge(e, on=['pt', 'time'], how='left')
d['heat'] = (d.temperature_2m >= 25).astype(int); d['wet'] = (d.precipitation >= 0.5).astype(int)
d['late'] = d.late6 * 100; d['oog'] = d.out_of_ground; d['hr'] = d.t_call.dt.hour; d['dow'] = d.t_call.dt.dayofweek; d['mon'] = d.t_call.dt.month; d['wk'] = d.t_call.dt.to_period('W').astype(str)
FE = 'hr+dow+mon+yr+IncidentGroup+PropertyCategory+IncidentStationGround'
o = {'heat_n': int(d.heat.sum()), 'wet_n': int(d.wet.sum())}
for n, x in (('M1', ''), ('M2', '+oog'), ('M3', '+oog+city_load+ground_busy')):
    t = pf.feols(f'late ~ heat+wet{x} | {FE}', data=d, vcov={'CRV1': 'wk'}).tidy(); o[n] = {k: [round(float(t.loc[k, 'Estimate']), 2), round(float(t.loc[k, 'Std. Error']), 2)] for k in ('heat', 'wet')}
for k in ('heat', 'wet'): o['share_' + k] = [round(1 - o[m][k][0] / o['M1'][k][0], 2) for m in ('M2', 'M3')]
json.dump(o, open('res3_era5.json', 'w'), indent=1); print(o)
