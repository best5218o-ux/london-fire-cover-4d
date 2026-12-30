"""Table S2 intervals for every accounting variant, plus two leaner models (operations without weather; calendar + two load features)."""
exec(open('sim5.py').read().split("rand = [default_rng")[0])
i = pd.read_parquet('inc2.parquet', columns=['SecondPumpArriving_AttendanceTime', 'SecondPumpArriving_DeployedFromStation', 'IncidentStationGround', 't_call'])
x = i[i.SecondPumpArriving_AttendanceTime.notna()].copy(); del i
x['late2'] = (x.SecondPumpArriving_AttendanceTime > 480).astype(int); x['own2'] = x.SecondPumpArriving_DeployedFromStation.astype(str).str.upper().str.strip() == x.IncidentStationGround.astype(str).str.upper().str.strip()
b = x[x.t_call < '2025-01-01']; dl = b[~b.own2].late2.mean() - b[b.own2].late2.mean()
q = x[(x.t_call >= '2025-07-01') & x.own2].copy(); q['thour'] = q.t_call.dt.floor('h'); P2 = to_grid(pd.Series(dl, index=q.index).groupby([q.IncidentStationGround, q.thour]).sum())
T2 = T[['g', 'thour']].merge(B[['g', 'thour', 'p_cal+c_n_l1+busy']], on=['g', 'thour']); assert len(T2) == len(T)
S['two_load'] = grid(T2['p_cal+c_n_l1+busy']); ops = [c for c in T.columns if c.startswith('p_') and 'op' in c.lower()]; print('ops column', ops); S['ops'] = grid(T[ops[0]])
S['random'] = default_rng(100).random((H, NG))
Go = gain(own=True); Pall = to_grid(pen_table(True))
V8 = {'main': (G0, P0, 8), 'any_distance': (G0, P0, 999), 'move_30min': (gain(tau=30), P0, 8), 'own_only': (Go, P0, 8), 'late_only_credit': (gain(ev=False), P0, 8), 'home_value': (gain(value='in'), P0, 8),
      'second': (G0, P0 + P2, 8), 'own_only+second': (Go, P0 + P2, 8), 'donor_all_calls': (G0, Pall, 8)}
o = {}
for n, (G, Pn, km) in V8.items():
    r = {s: simulate(S[s], 3, G, Pn, km=km) for s in S}
    o[n] = {s: per(v) for s, v in r.items()}
    for s in ('reactive', 'calendar_gbm'): o[n]['full-' + s] = boot(r['full'], r[s])
    if n == 'main':
        for a, c in (('ops', 'reactive'), ('ops', 'calendar_gbm'), ('full', 'ops'), ('full', 'two_load')): o[n][a + '-' + c + '*'] = boot(r[a], r[c])
    print(n, json.dumps(o[n]), flush=True)
json.dump(o, open('res3_sim8.json', 'w'), indent=1)
