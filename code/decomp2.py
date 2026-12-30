"""v2 mechanism: (i) fixed-effects linear probability models (ground, property, incident group, hour, weekday, month, year),
week-clustered SE, mediation by out-of-ground and load; week-block bootstrap of the attenuation share;
(ii) matched decomposition with year added to strata, week-block bootstrap CI; (iii) late10 robustness; (iv) OOG classes."""
import pandas as pd, numpy as np, json, pyfixest as pf
d = pd.read_parquet('inc2.parquet', columns=['t_call', 'att', 'late6', 'late10', 'out_of_ground', 'oog_class', 'temperature_2m', 'precipitation', 'city_load',
                                                         'ground_busy', 'IncidentGroup', 'IncidentStationGround', 'PropertyCategory', 'TravelTimeSeconds', 'TurnoutTimeSeconds'])
d = d[d.att.notna()].dropna(subset=['temperature_2m', 'precipitation', 'city_load']).reset_index(drop=True)
import gc
d['heat'] = (d.temperature_2m >= 25).astype(np.int8); d['wet'] = (d.precipitation >= 0.5).astype(np.int8)
d['hr'] = d.t_call.dt.hour; d['dow'] = d.t_call.dt.dayofweek; d['mon'] = d.t_call.dt.month; d['yr'] = d.t_call.dt.year
d['wk'] = pd.factorize(d.t_call.dt.to_period('W'))[0]
for c in ['IncidentGroup', 'IncidentStationGround', 'PropertyCategory']: d[c + '_c'] = d[c].astype('category').cat.codes
d['late'] = d.late6 * 100; d['late10p'] = d.late10 * 100; d['oog'] = d.out_of_ground; d['oogpp'] = d.oog * 100
d['att_s'] = d.att
FE = 'hr+dow+mon+yr+IncidentGroup_c+PropertyCategory_c+IncidentStationGround_c'
res = {'n': int(len(d)), 'late_by_year': d.groupby('yr').late6.mean().round(4).to_dict(), 'oog_by_year': d.groupby('yr').oog.mean().round(4).to_dict(),
       'heat_incidents_by_year': d[d.heat == 1].groupby('yr').size().to_dict()}
def fe(y, rhs, data=d):
    m = pf.feols(f'{y} ~ {rhs} | {FE}', data=data, vcov={'CRV1': 'wk'}); t = m.tidy()
    return {k: dict(b=round(float(t.loc[k, 'Estimate']), 3), se=round(float(t.loc[k, 'Std. Error']), 3)) for k in t.index}
res['FE_late6'] = {'M1': fe('late', 'heat+wet'), 'M2_oog': fe('late', 'heat+wet+oog'), 'M3_oog_load': fe('late', 'heat+wet+oog+city_load+ground_busy')}
res['FE_late10'] = {'M1': fe('late10p', 'heat+wet'), 'M2_oog': fe('late10p', 'heat+wet+oog')}
res['FE_att_s'] = {'M1': fe('att_s', 'heat+wet'), 'M2_oog': fe('att_s', 'heat+wet+oog')}
res['FE_oog'] = fe('oogpp', 'heat+wet')
res['FE_load'] = fe('city_load', 'heat+wet')
# week-block bootstrap of attenuation share for heat and wet (B=200)
rng = np.random.default_rng(3); weeks = d.wk.unique(); idx = d.groupby('wk').indices; sh = {'heat': [], 'wet': []}
S0 = d[['late','heat','wet','oog','hr','dow','mon','yr','IncidentGroup_c','PropertyCategory_c','IncidentStationGround_c']].copy()
for b in range(100):
    pick = rng.choice(weeks, len(weeks)); rows = np.concatenate([idx[w] for w in pick]); s = S0.iloc[rows]
    m1 = pf.feols(f'late ~ heat+wet | {FE}', data=s).coef(); m2 = pf.feols(f'late ~ heat+wet+oog | {FE}', data=s).coef()
    for k in sh: sh[k].append(1 - m2[k] / m1[k])
    del s; gc.collect()
res['FE_availability_share'] = {k: dict(point=round(1 - res['FE_late6']['M2_oog'][k]['b'] / res['FE_late6']['M1'][k]['b'], 3),
                                        ci95=[round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]) for k, v in sh.items()}
# matched decomposition with year in strata + week-block bootstrap
d['stratum'] = d.hr.astype(str) + '_' + (d.dow >= 5).astype(int).astype(str) + '_' + d.mon.astype(str) + '_' + d.yr.astype(str)
d['stress'] = np.select([d.heat == 1, d.wet == 1], ['heat', 'rain'], 'normal')
def decomp(D, s):
    S = D[D.stress == s]; N = D[D.stress == 'normal']
    w = S.stratum.value_counts(normalize=True); Nw = N[N.stratum.isin(w.index)]
    wt = Nw.stratum.map(w) / Nw.stratum.map(Nw.stratum.value_counts())
    yN = np.average(Nw.late6, weights=wt); sa = np.average(Nw.oog, weights=wt)
    g0 = np.average(Nw.late6[Nw.oog == 0], weights=wt[Nw.oog == 0]); g1 = np.average(Nw.late6[Nw.oog == 1], weights=wt[Nw.oog == 1])
    tot = S.late6.mean() - yN; comp = (S.oog.mean() - sa) * (g1 - g0)
    return dict(normal=yN, stress=S.late6.mean(), total=tot, availability=comp, share=comp / tot, oog_normal=sa, oog_stress=S.oog.mean(), n=len(S))
for s in ['heat', 'rain']:
    p = decomp(d, s); bs = []
    D0 = d[['stress','stratum','late6','oog']]
    for b in range(200):
        pick = rng.choice(weeks, len(weeks)); rows = np.concatenate([idx[w] for w in pick]); bs.append(decomp(D0.iloc[rows], s))
    res[f'matched_year_{s}'] = {k: round(float(v), 4) for k, v in p.items()} | {
        'total_ci95': [round(float(np.percentile([x['total'] for x in bs], q)), 4) for q in (2.5, 97.5)],
        'share_ci95': [round(float(np.percentile([x['share'] for x in bs], q)), 3) for q in (2.5, 97.5)]}
# OOG classes: shares overall and by stress
res['oog_class_share'] = d.oog_class.value_counts(normalize=True).round(4).to_dict()
res['oog_class_late'] = d.groupby('oog_class').late6.mean().round(4).to_dict()
res['oog_class_by_stress'] = d.groupby('stress').oog_class.value_counts(normalize=True).round(4).unstack().to_dict('index')
res['oog_class_travel_median'] = d.groupby('oog_class').TravelTimeSeconds.median().to_dict()
json.dump(res, open('res2_mech.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items()}, indent=1, default=float))
