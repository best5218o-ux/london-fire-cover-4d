"""v2 incident table. Changes vs v1: weather in London local time; station pump complement from Resource_Code
(142 pumps, 102 stations); station busy = the station's own pumps (by home station) committed at call time; first pump
source classes; arrival time for causal 'known late' features."""
import pandas as pd, numpy as np
R = 'raw/'
inc = pd.concat([pd.read_parquet(R + 'inc18.parquet'), pd.read_parquet(R + 'inc24.parquet')])
inc['DateOfCall'] = pd.to_datetime(inc['DateOfCall'])
inc = inc[inc.DateOfCall >= '2021-01-01'].copy()
inc['t_call'] = pd.to_datetime(inc.DateOfCall.dt.strftime('%Y-%m-%d') + ' ' + inc.TimeOfCall.astype(str), errors='coerce')
for c in ['FirstPumpArriving_AttendanceTime', 'SecondPumpArriving_AttendanceTime', 'Easting_rounded', 'Northing_rounded', 'NumCalls']:
    inc[c] = pd.to_numeric(inc[c], errors='coerce')
inc = inc.drop_duplicates('IncidentNumber')
inc['IncidentStationGround'] = inc.IncidentStationGround.astype(str)

m = pd.concat([pd.read_csv(R + 'LFB%20Mobilisation%20data%20from%202021%20-%202024.csv', low_memory=False),
               pd.read_csv(R + 'LFB%20Mobilisation%20data%20from%202025.csv', low_memory=False)])
m.columns = [c.replace('\ufeff', '') for c in m.columns]
for c in ['DateAndTimeMobilised', 'DateAndTimeArrived', 'DateAndTimeLeft']:
    # mobilisation timestamps are published in UTC; incident call times are London local time -> convert
    m[c] = pd.to_datetime(m[c], dayfirst=True, errors='coerce', format='mixed').dt.tz_localize('UTC').dt.tz_convert('Europe/London').dt.tz_localize(None)
for c in ['TurnoutTimeSeconds', 'TravelTimeSeconds', 'PerformanceReporting', 'CalYear', 'PumpOrder']:
    m[c] = pd.to_numeric(m[c], errors='coerce')
m = m.dropna(subset=['DateAndTimeMobilised'])
# home station of each pump (per year) = station it is most often deployed from while at home
h = m[m.DeployedFromLocation == 'Home Station']
home = h.groupby(['CalYear', 'Resource_Code']).DeployedFromStation_Name.agg(lambda s: s.value_counts().index[0]).rename('home').reset_index()
m = m.merge(home, on=['CalYear', 'Resource_Code'], how='left')
m['home'] = m.home.fillna(m.DeployedFromStation_Name)
cap = home.groupby(['CalYear', 'home']).Resource_Code.nunique().rename('cap').reset_index()
print('pumps per year', home.groupby('CalYear').Resource_Code.nunique().to_dict())
end = m.DateAndTimeLeft.fillna(m.DateAndTimeArrived + pd.Timedelta(minutes=20)).fillna(m.DateAndTimeMobilised + pd.Timedelta(minutes=30))
m['t_end'] = end + pd.to_timedelta(m.TravelTimeSeconds.fillna(300).clip(0, 1800), unit='s')
m = m[(m.t_end > m.DateAndTimeMobilised) & ((m.t_end - m.DateAndTimeMobilised) < pd.Timedelta(hours=24))]
# city-wide committed pumps (minute grid); value at minute t counts commitments that started before t
ev = pd.concat([pd.Series(1, index=m.DateAndTimeMobilised.dt.floor('min') + pd.Timedelta(minutes=1)),
                pd.Series(-1, index=m.t_end.dt.ceil('min'))]).groupby(level=0).sum().sort_index()
grid = pd.date_range('2021-01-01', '2026-11-01', freq='min')
load = ev.reindex(grid, fill_value=0).cumsum()
# own-station committed pumps (by home station)
st = pd.concat([pd.DataFrame({'t': m.DateAndTimeMobilised.dt.floor('min') + pd.Timedelta(minutes=1), 'stn': m.home, 'd': 1}),
                pd.DataFrame({'t': m.t_end.dt.ceil('min'), 'stn': m.home, 'd': -1})]).groupby(['stn', 't']).d.sum().reset_index().sort_values(['stn', 't'])
st['busy'] = st.groupby('stn').d.cumsum()
st[['stn', 't', 'busy']].to_parquet('station_busy_events.parquet')
inc['tmin'] = inc.t_call.dt.floor('min')
inc['city_load'] = load.reindex(inc.tmin).values
inc = inc.sort_values('tmin')
tmp = pd.merge_asof(inc[['IncidentNumber', 'tmin', 'IncidentStationGround']], st.sort_values('t').rename(columns={'stn': 'IncidentStationGround', 't': 'tmin'})[['tmin', 'IncidentStationGround', 'busy']],
                    on='tmin', by='IncidentStationGround', direction='backward')
inc = inc.merge(tmp[['IncidentNumber', 'busy']].rename(columns={'busy': 'ground_busy'}), on='IncidentNumber', how='left')
inc['yr'] = inc.t_call.dt.year
inc = inc.merge(cap.rename(columns={'CalYear': 'yr', 'home': 'IncidentStationGround', 'cap': 'ground_cap'}), on=['yr', 'IncidentStationGround'], how='left')
inc['ground_cap'] = inc.ground_cap.fillna(1)
inc['ground_busy'] = inc.ground_busy.fillna(0).clip(lower=0)
inc['ground_busy'] = np.minimum(inc.ground_busy, inc.ground_cap)
fp = m[m.PerformanceReporting == 1].drop_duplicates('IncidentNumber')[['IncidentNumber', 'TurnoutTimeSeconds', 'TravelTimeSeconds', 'DeployedFromLocation', 'home']].rename(columns={'home': 'fp_home'})
inc = inc.merge(fp, on='IncidentNumber', how='left')
# weather, local time, nearest of 5 points
w = pd.read_parquet(R + 'weather_local_aligned.parquet').sort_values(['pt', 'time'])
w['rain3h'] = w.groupby('pt').precipitation.transform(lambda s: s.rolling(3, min_periods=1).sum())
pts_en = {'C': (529000, 180500), 'N': (529000, 193000), 'S': (529000, 168000), 'E': (543000, 182000), 'W': (512000, 179500)}
E = inc.Easting_rounded.fillna(529000).values; N = inc.Northing_rounded.fillna(180500).values
keys = list(pts_en); D = np.stack([(E - pts_en[k][0]) ** 2 + (N - pts_en[k][1]) ** 2 for k in keys])
inc['pt'] = np.array(keys)[D.argmin(0)]
inc['thour'] = inc.t_call.dt.floor('h')
inc = inc.merge(w.rename(columns={'time': 'thour'})[['pt', 'thour', 'temperature_2m', 'precipitation', 'rain3h', 'wind_gusts_10m']], on=['pt', 'thour'], how='left')
inc['att'] = inc.FirstPumpArriving_AttendanceTime
inc['late6'] = (inc.att > 360).astype(float).where(inc.att.notna())
inc['late10'] = (inc.att > 600).astype(float).where(inc.att.notna())
inc['out_of_ground'] = (inc.FirstPumpArriving_DeployedFromStation.astype(str) != inc.IncidentStationGround).astype(float).where(inc.att.notna())
inc['standby_fp'] = (inc.DeployedFromLocation == 'Other Station').astype(float).where(inc.att.notna())
inc['oog_class'] = np.select([inc.out_of_ground != 1, inc.ground_busy >= inc.ground_cap, inc.ground_busy > 0], ['in_ground', 'A_all_own_committed', 'B_some_committed'], 'C_none_committed')
inc['flood'] = (inc.SpecialServiceType.astype(str) == 'Flooding').astype(int)
inc['t_arrive'] = inc.t_call + pd.to_timedelta(inc.att.fillna(0), unit='s')
chk = inc[['IncidentNumber', 't_call']].merge(m[m.PumpOrder == 1].drop_duplicates('IncidentNumber')[['IncidentNumber', 'DateAndTimeMobilised']], on='IncidentNumber')
dt = (chk.DateAndTimeMobilised - chk.t_call).dt.total_seconds() / 60
print('mobilised minus call (min): median', dt.median(), 'share<-5min', (dt < -5).mean(), 'by month', dt.groupby(chk.t_call.dt.month).median().to_dict())
inc.to_parquet('inc2.parquet')
load.to_frame('city_load').to_parquet('city_load2_min.parquet')
cap.to_parquet('cap_by_year.parquet')
f = inc[inc.att.notna()]
print(len(inc), len(f)); print(f.oog_class.value_counts(normalize=True).round(4)); print(f.groupby('oog_class').late6.mean().round(4))
print(f.groupby('yr').agg(late=('late6', 'mean'), oog=('out_of_ground', 'mean'), n=('att', 'size')).round(4))
