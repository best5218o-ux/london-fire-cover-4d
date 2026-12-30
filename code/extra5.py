"""Heat and rain effects in seconds (attendance, travel), missing first-pump times, hour counts, eligible-donor shortfall."""
import json, gc
import pandas as pd, pyfixest as pf
import pyarrow.parquet as pq
names = pq.ParquetFile('inc2.parquet').schema.names; trav = [c for c in names if 'trav' in c.lower()]; print(trav)
C = ['att', 'temperature_2m', 'precipitation', 'out_of_ground', 't_call', 'IncidentGroup', 'PropertyCategory', 'IncidentStationGround', 'yr'] + trav[:1]
d = pd.read_parquet('inc2.parquet', columns=C); d['heat'] = (d.temperature_2m >= 25).astype(int); d['wet'] = (d.precipitation >= .5).astype(int)
o = {'missing_first_pump_pct': {int(k): round(100 * v, 2) for k, v in d.att.isna().groupby(d.heat).mean().items()}, 'missing_n': int(d.att.isna().sum())}
o['missing_by_group'] = {k: round(100 * v, 2) for k, v in d.att.isna().groupby(d.IncidentGroup).mean().items()}
d = d[d.att.notna()].copy(); t = trav[0]; o['median_travel_all'] = float(d[t].median())
d['hr'] = d.t_call.dt.hour; d['dow'] = d.t_call.dt.dayofweek; d['mon'] = d.t_call.dt.month; d['wk'] = pd.factorize(d.t_call.dt.to_period('W'))[0]
for c in ('IncidentGroup', 'PropertyCategory', 'IncidentStationGround'): d[c] = d[c].astype('category').cat.codes.astype('int32')
d = d.drop(columns=['t_call', 'temperature_2m', 'precipitation']); FE = 'hr+dow+mon+yr+IncidentGroup+PropertyCategory+IncidentStationGround'
for n, f, y in (('att', f'att ~ heat+wet|{FE}', 'att'), ('travel', f'{t} ~ heat+wet|{FE}', t), ('travel_same_source', f'{t} ~ heat+wet+out_of_ground|{FE}', t)):
    m = pf.feols(f, data=d.dropna(subset=[y]), vcov={'CRV1': 'wk'}, store_data=False, copy_data=False); q = m.tidy(); o[n] = {v: [round(float(q.loc[v, 'Estimate']), 2), round(float(q.loc[v, 'Std. Error']), 2)] for v in ('heat', 'wet')}; del m; gc.collect()
w = pd.concat([pd.read_parquet(f) for f in []]) if False else None
json.dump(o, open('res3_extra5.json', 'w'), indent=1); print(json.dumps(o, indent=1))
