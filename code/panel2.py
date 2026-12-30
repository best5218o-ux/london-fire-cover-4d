"""v2 ground x hour panel: causal features only (state at hour start; late status counted only once the first pump has arrived)."""
import pandas as pd, numpy as np
d = pd.read_parquet('inc2.parquet')
grounds = d.IncidentStationGround.value_counts(); grounds = sorted(grounds[grounds > 2000].index)
d = d[d.IncidentStationGround.isin(grounds)].copy()
d['late_inc'] = d.late6.fillna(0); d['oog_late'] = ((d.out_of_ground == 1) & (d.late6 == 1)).astype(int)
hours = pd.date_range('2021-01-01', '2026-10-30 23:00', freq='h')
idx = pd.MultiIndex.from_product([grounds, hours], names=['g', 'thour'])
def agg(key, cols):
    return d.groupby(['IncidentStationGround', key]).agg(**cols).rename_axis(['g', 'thour'])
A = agg('thour', dict(n=('IncidentNumber', 'size'), late=('late_inc', 'sum'), oog_late=('oog_late', 'sum'), flood=('flood', 'sum')))
d['khour'] = (d.t_arrive.dt.floor('h') + pd.Timedelta(hours=1)).where(d.att.notna())   # first hour in which the late status is known
K = d[d.late_inc == 1].groupby(['IncidentStationGround', 'khour']).size().rename('late_known').rename_axis(['g', 'thour'])
P = pd.concat([A, K], axis=1).reindex(idx, fill_value=0).fillna(0).reset_index()
P['gid'] = P.g.astype('category').cat.codes
P = P.sort_values(['g', 'thour']).reset_index(drop=True)
gb = P.groupby('g', sort=False)
roll = lambda col, k, shift: gb[col].transform(lambda s: s.shift(shift).rolling(k, min_periods=1).sum())
for k in [1, 3, 24]:
    P[f'g_n_l{k}'] = roll('n', k, 1)
    P[f'g_late_l{k}'] = roll('late_known', k, 0)       # late_known at hour t counts arrivals completed before t
P['g_flood_l3'] = roll('flood', 3, 1)
C = P.groupby('thour')[['n', 'flood', 'late_known']].sum().reindex(hours, fill_value=0)
C['c_n_l1'] = C.n.shift(1); C['c_n_l3'] = C.n.shift(1).rolling(3, min_periods=1).sum()
C['c_flood_l1'] = C.flood.shift(1); C['c_flood_l3'] = C.flood.shift(1).rolling(3, min_periods=1).sum()
C['c_late_l1'] = C.late_known; C['c_late_l3'] = C.late_known.rolling(3, min_periods=1).sum()
P = P.merge(C[['c_n_l1', 'c_n_l3', 'c_flood_l1', 'c_flood_l3', 'c_late_l1', 'c_late_l3']], left_on='thour', right_index=True)
load = pd.read_parquet('city_load2_min.parquet').city_load
P['city_load_t'] = load.reindex(P.thour).values
# own pumps committed at hour start and complement
st = pd.read_parquet('station_busy_events.parquet').rename(columns={'stn': 'g', 't': 'thour'}).sort_values('thour')
P = P.sort_values('thour')
P = pd.merge_asof(P, st[['thour', 'g', 'busy']], on='thour', by='g', direction='backward')
P['busy'] = P.busy.fillna(0).clip(lower=0)
cap = pd.read_parquet('cap_by_year.parquet').rename(columns={'home': 'g'})
P['yr'] = P.thour.dt.year
P = P.merge(cap.rename(columns={'CalYear': 'yr'}), on=['yr', 'g'], how='left'); P['cap'] = P.cap.fillna(1)
P['g_free'] = (P.cap - P.busy).clip(lower=0)
# weather at the ground's own nearest ERA5 point (local time)
cen = d.dropna(subset=['Easting_rounded']).groupby('IncidentStationGround')[['Easting_rounded', 'Northing_rounded']].median()
pts_en = {'C': (529000, 180500), 'N': (529000, 193000), 'S': (529000, 168000), 'E': (543000, 182000), 'W': (512000, 179500)}
gpt = {g: min(pts_en, key=lambda k: (cen.loc[g].Easting_rounded - pts_en[k][0]) ** 2 + (cen.loc[g].Northing_rounded - pts_en[k][1]) ** 2) for g in grounds}
P['pt'] = P.g.map(gpt)
w = pd.read_parquet('raw/weather_local_aligned.parquet').sort_values(['pt', 'time'])
w['rain3'] = w.groupby('pt').precipitation.transform(lambda s: s.rolling(3, min_periods=1).sum())
w['rain24'] = w.groupby('pt').precipitation.transform(lambda s: s.rolling(24, min_periods=1).sum())
wf = w.rename(columns={'time': 'thour', 'precipitation': 'wf_precipitation', 'temperature_2m': 'wf_temperature_2m', 'wind_gusts_10m': 'wf_wind_gusts_10m', 'rain3': 'wf_rain3', 'rain24': 'wf_rain24'})
P = P.merge(wf[['pt', 'thour', 'wf_precipitation', 'wf_temperature_2m', 'wf_wind_gusts_10m', 'wf_rain3', 'wf_rain24']], on=['pt', 'thour'], how='left')
wo = w.assign(thour=w.time + pd.Timedelta(hours=1)).rename(columns={'precipitation': 'wo_precipitation', 'temperature_2m': 'wo_temperature_2m'})
P = P.merge(wo[['pt', 'thour', 'wo_precipitation', 'wo_temperature_2m']], on=['pt', 'thour'], how='left')
P['hour'] = P.thour.dt.hour; P['dow'] = P.thour.dt.dayofweek; P['month'] = P.thour.dt.month
P['y_any_late'] = (P.late > 0).astype(np.int8); P['y_oog_late'] = (P.oog_late > 0).astype(np.int8); P['y_inc'] = (P.n > 0).astype(np.int8)
for c in P.columns:
    if P[c].dtype == 'float64': P[c] = P[c].astype('float32')
P = P.sort_values(['g', 'thour']).reset_index(drop=True)
P.to_parquet('panel2.parquet')
print(P.shape, len(grounds), P.y_any_late.mean(), P.y_oog_late.mean(), P[['g_free', 'cap']].describe().T)
