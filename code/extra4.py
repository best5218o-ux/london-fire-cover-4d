"""Adjusted rise in heat of out-of-ground service without a committed own pump, with 500 m cell effects; month-by-year FE; clean subset."""
import pandas as pd, numpy as np, json, pyfixest as pf
import sys, gc
C = ['att','temperature_2m','precipitation','late6','oog_class','out_of_ground','t_call','IncidentGroup','PropertyCategory','IncidentStationGround','yr','Easting_rounded','Northing_rounded','ground_busy','city_load']
d = pd.read_parquet('inc2.parquet', columns=C); d = d[d.att.notna()].copy()
d['heat'] = (d.temperature_2m >= 25).astype(int); d['wet'] = (d.precipitation >= .5).astype(int); d['late'] = d.late6 * 100.
d['c'] = (d.oog_class == 'C_none_committed') * 100.; d['a'] = d.oog_class.isin(['A_all_own_committed', 'B_some_committed']) * 100.; d['o'] = d.out_of_ground * 100.; d['oog'] = d.out_of_ground
d['hr'] = d.t_call.dt.hour; d['dow'] = d.t_call.dt.dayofweek; d['mon'] = d.t_call.dt.month; d['wk'] = d.t_call.dt.to_period('W').astype(str); d['ym'] = d.t_call.dt.to_period('M').astype(str); d['hd'] = d.hr * 10 + d.dow
FE = 'hr+dow+mon+yr+IncidentGroup+PropertyCategory+IncidentStationGround'
d['cell'] = (d.Easting_rounded // 500).astype('Int64').astype(str) + '_' + (d.Northing_rounded // 500).astype('Int64').astype(str) + '_' + d.IncidentStationGround.astype(str)
dw = (d.PropertyCategory == 'Dwelling').values; hasxy = d.Easting_rounded.notna().values
for c in ('IncidentGroup','PropertyCategory','IncidentStationGround','wk','ym','cell'): d[c] = d[c].astype('category').cat.codes.astype('int32')
for c in d.select_dtypes('float64'): d[c] = d[c].astype('float64')
d = d.drop(columns=['t_call','oog_class','att','Easting_rounded','Northing_rounded','late6','temperature_2m','precipitation'])
import re
def co(f, x):
    v = [c for c in dict.fromkeys(re.findall(r'\w+', f) + ['wk']) if c in x.columns]
    m = pf.feols(f, data=x[v].dropna(), vcov={'CRV1': 'wk'}, store_data=False, copy_data=False, lean=False); t = m.tidy(); del m; gc.collect(); return [round(float(t.loc['heat', 'Estimate']), 2), round(float(t.loc['heat', 'Std. Error']), 2)]
o = {}
for n, x in (('all', d), ('dwelling', d[dw])):
    o[n] = {'any_oog': co(f'o ~ heat+wet|{FE}', x), 'none_committed': co(f'c ~ heat+wet|{FE}', x), 'some_or_all': co(f'a ~ heat+wet|{FE}', x)}
fr = d[(d.ground_busy == 0).values & hasxy]
o['free_n'] = len(fr); o['free_ground_FE'] = co(f'o ~ heat+wet|{FE}', fr); o['free_cell_FE'] = co(f'o ~ heat+wet|{FE}+cell', fr); o['free_cell_FE_load'] = co(f'o ~ heat+wet+city_load|{FE}+cell', fr)
F2 = 'hd+ym+IncidentGroup+PropertyCategory+IncidentStationGround'
a, b, c = co(f'late ~ heat+wet|{F2}', d), co(f'late ~ heat+wet+oog|{F2}', d), co(f'late ~ heat+wet+oog+city_load+ground_busy|{F2}', d); o['ym_hd'] = [a, b, c, round(1 - b[0] / a[0], 2), round(1 - c[0] / a[0], 2)]
json.dump(o, open('res3_extra4.json', 'w'), indent=1); print(json.dumps(o))
