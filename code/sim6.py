"""Field check: which station is recorded for a pump on standby; and replay variant adding second-pump loss at the donor."""
import re
src = open('sim5.py').read().split("rand = [default_rng")[0]
exec(src)
i = pd.read_parquet('inc2.parquet')
s = i[(i.standby_fp == 1) & i.att.notna()]
o = {'standby_n': len(s), 'standby_oog': round(float(s.out_of_ground.mean()), 3), 'standby_oog_heat': round(float(s[s.temperature_2m >= 25].out_of_ground.mean()), 3)}
cols = [c for c in i.columns if 'econd' in c or 'home' in c.lower()]; print(cols, o)
a2 = [c for c in cols if 'AttendanceTime' in c][0]; s2 = [c for c in cols if 'Station' in c and 'Deployed' in c][0]
x = i[i[a2].notna()].copy(); x['late2'] = (x[a2] > 480).astype(int); x['own2'] = (x[s2].astype(str).str.upper().str.strip() == x.IncidentStationGround.astype(str).str.upper().str.strip())
b = x[x.t_call < '2025-01-01']; l_own, l_oth = b[b.own2].late2.mean(), b[~b.own2].late2.mean()
o.update(second_n=len(x), late2_own=round(float(l_own), 3), late2_other=round(float(l_oth), 3))
q = x[(x.t_call >= '2025-07-01') & x.own2].copy(); q['thour'] = q.t_call.dt.floor('h')
P2 = to_grid(pd.Series(max(l_oth - l_own, 0), index=q.index).groupby([q.IncidentStationGround, q.thour]).sum())
for sn, sc in {**S, 'random': default_rng(100).random((H, NG))}.items():
    r = simulate(sc, 3, G0, P0 + P2); o[f'second_pump_loss_K3_{sn}'] = [per(r), round(float(r[:, 0].sum() - r[:, 1].sum()), 1)]
r1, r2 = simulate(S['full'], 3, G0, P0 + P2), simulate(S['calendar_gbm'], 3, G0, P0 + P2); o['boot_full-calendar'] = boot(r1, r2)
json.dump(o, open('res3_sim6.json', 'w'), indent=1); print(json.dumps(o, indent=1))
