"""Bootstrap intervals for the variants, the combined strict variant, and triggers; and a location-expected benchmark for out-of-ground service."""
src = open('sim5.py').read().split("rand = [default_rng")[0]; exec(src)
o = {}
i = pd.read_parquet('inc2.parquet')
a2, s2 = 'SecondPumpArriving_AttendanceTime', 'SecondPumpArriving_DeployedFromStation'
x = i[i[a2].notna()].copy(); x['late2'] = (x[a2] > 480).astype(int); x['own2'] = x[s2].astype(str).str.upper().str.strip() == x.IncidentStationGround.astype(str).str.upper().str.strip()
b = x[x.t_call < '2025-01-01']; dl = b[~b.own2].late2.mean() - b[b.own2].late2.mean()
q = x[(x.t_call >= '2025-07-01') & x.own2].copy(); q['thour'] = q.t_call.dt.floor('h'); P2 = to_grid(pd.Series(dl, index=q.index).groupby([q.IncidentStationGround, q.thour]).sum())
Go = gain(own=True)
for n, G, Pn in (('main', G0, P0), ('own_only', Go, P0), ('second', G0, P0 + P2), ('own_only+second', Go, P0 + P2), ('30min', gain(tau=30), P0)):
    r = {s: simulate(S[s], 3, G, Pn) for s in ('full', 'calendar_gbm', 'reactive')}
    o[n] = {s: per(v) for s, v in r.items()}; o[n]['full-reactive'] = boot(r['full'], r['reactive']); o[n]['full-calendar'] = boot(r['full'], r['calendar_gbm'])
for tn in ('weather', 'load', 'model'):
    r = {s: simulate(S[s], 5, G0, P0, hs=trig[tn]) for s in ('full', 'calendar_gbm', 'reactive')}
    o['trig_' + tn] = {'full-reactive': boot(r['full'], r['reactive']), 'full-calendar': boot(r['full'], r['calendar_gbm'])}
# location benchmark: out-of-ground share of the same small cell when load is low, own pumps free, not hot
f = i[i.att.notna()].copy(); f['heat'] = f.temperature_2m >= 25; f['cell'] = (f.Easting_rounded // 500).astype('Int64').astype(str) + '_' + (f.Northing_rounded // 500).astype('Int64').astype(str) + '_' + f.IncidentStationGround.astype(str)
f = f[f.Easting_rounded.notna()]; fr = f[f.ground_busy == 0]
base = fr[(fr.city_load <= 8) & ~fr.heat]; g = base.groupby('cell').out_of_ground.agg(['mean', 'size']); g = g[g['size'] >= 20]['mean']
fr = fr.assign(e=fr.cell.map(g)); k = fr[fr.e.notna()]
o['location'] = {'coverage': round(len(k) / len(fr), 3), **{('heat' if h else 'normal'): {'obs': round(float(z.out_of_ground.mean()), 3), 'exp': round(float(z.e.mean()), 3), 'n': len(z)} for h, z in k.groupby('heat')}}
w = k[k.PropertyCategory == 'Dwelling']; o['location_dwelling'] = {('heat' if h else 'normal'): {'obs': round(float(z.out_of_ground.mean()), 3), 'exp': round(float(z.e.mean()), 3)} for h, z in w.groupby('heat')}
json.dump(o, open('res3_sim7.json', 'w'), indent=1); print(json.dumps(o, indent=1))
