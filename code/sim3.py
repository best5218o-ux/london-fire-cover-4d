"""v2 counterfactual replay with corrected pump complements, move delay, gain/penalty variants, 4x4 trigger x targeting,
thresholds fixed on the validation period, week-block bootstrap."""
import pandas as pd, numpy as np, json
import sys
TG = sys.argv[1] if len(sys.argv) > 1 else 'y_any_late'
T = pd.read_parquet(f'test_pred2_{TG}.parquet'); V = pd.read_parquet(f'valid_pred2_{TG}.parquet')
d = pd.read_parquet('inc2.parquet'); d = d[d.att.notna()].copy()
tr = d[d.t_call < '2025-01-01']; tst = d[d.t_call >= '2025-07-01'].copy()
# probabilities from training years
on_in = 1 - tr[tr.out_of_ground == 0].groupby('IncidentStationGround').late6.mean()
sb = tr[tr.standby_fp == 1]; sb_pool = 1 - sb.late6.mean()
sbg = sb.groupby('IncidentStationGround').late6.agg(['mean', 'size']); on_sb = (1 - sbg['mean']).where(sbg['size'] >= 30)
late_oog = tr[tr.out_of_ground == 1].groupby('IncidentStationGround').late6.mean(); late_in = 1 - on_in
info = dict(p_on_time_in_ground=round(float(1 - tr[tr.out_of_ground == 0].late6.mean()), 4), p_on_time_standby_pump=round(float(sb_pool), 4),
            standby_first_pump_share=round(float(tr.standby_fp.mean()), 4))
tst['oog_late'] = ((tst.out_of_ground == 1) & (tst.late6 == 1))
tst['min_in_hour'] = tst.t_call.dt.minute
tst['ownbusy'] = tst.oog_class.isin(['A_all_own_committed', 'B_some_committed'])
def gain_table(tau, value, own_only):
    q = tst[tst.oog_late & (tst.min_in_hour >= tau)]
    if own_only: q = q[q.ownbusy]
    q = q.sort_values('t_call').drop_duplicates(['IncidentStationGround', 'thour'])
    v = q.IncidentStationGround.map(on_in if value == 'in_ground' else on_sb).fillna(info['p_on_time_in_ground'] if value == 'in_ground' else sb_pool)
    return v.groupby([q.IncidentStationGround, q.thour]).sum()
def pen_table(strict):
    q = tst[tst.out_of_ground == 0]
    if not strict: q = q[q.ground_busy >= q.ground_cap - 1]
    v = (q.IncidentStationGround.map(late_oog).fillna(0.59) - q.IncidentStationGround.map(late_in).fillna(0.21)).clip(lower=0)
    return v.groupby([q.IncidentStationGround, q.thour]).sum()
variants = {'v1_gain(in-ground)_tau0_pen(last-pump)': (0, 'in_ground', False, False),
            'MAIN_gain(standby-empirical)_tau15_pen(last-pump)': (15, 'standby', False, False),
            'gain(standby)_tau15_own-committed-only': (15, 'standby', True, False),
            'gain(standby)_tau15_pen(strict-all-in-ground)': (15, 'standby', False, True),
            'gain(standby)_tau30_pen(last-pump)': (30, 'standby', False, False)}
T = T.set_index(['g', 'thour'])
rng = np.random.default_rng(9); T['p_rand'] = rng.random(len(T))
T['stress'] = (T.wf_temperature_2m >= 25) | (T.wf_precipitation >= 0.5)
T = T.reset_index()
hr = T.groupby('thour').agg(ai=('p_full', 'sum'), load=('city_load_t', 'max'), wx=('stress', 'max'))
Vh = V.groupby('thour').agg(ai=('p_full', 'sum'), load=('city_load_t', 'max'))
thr_ai, thr_load = Vh.ai.quantile(0.9), Vh.load.quantile(0.9)
triggers = {'every_hour': hr.index, 'weather_rule': hr[hr.wx].index, 'load_rule_valid90': hr[hr.load >= thr_load].index, 'ai_rule_valid90': hr[hr.ai >= thr_ai].index}
total_late = int(T.late.sum())
def evaluate(score, K, hours, gcol, pcol, X=None):
    X = T if X is None else X
    X = X[X.thour.isin(hours)]
    r = X[X.groupby('thour')[score].rank(ascending=False, method='first') <= K]
    Xd = X[X.cap >= 2]; dn = Xd[Xd.groupby('thour')[score].rank(ascending=True, method='first') <= K]
    return len(r), r[gcol].sum(), dn[pcol].sum()
res = {'info': info, 'thresholds': dict(ai_city_sum=round(float(thr_ai), 3), load=float(thr_load)), 'trigger_hours': {k: int(len(v)) for k, v in triggers.items()},
       'test_late_first_pump': total_late, 'n_test_hours': int(hr.shape[0])}
scores = {'random': 'p_rand', 'climatology': 'p_clim', 'lr4': 'p_lr4', 'ai': 'p_full'}
for vname, (tau, val, own, strict) in variants.items():
    T['gain'] = T.set_index(['g', 'thour']).index.map(gain_table(tau, val, own)).fillna(0).values
    T['pen'] = T.set_index(['g', 'thour']).index.map(pen_table(strict)).fillna(0).values
    T[f'gain_{vname}'] = T.gain; T[f'pen_{vname}'] = T.pen
    out = {}
    for K in [3, 5, 10]:
        for sn, sc in scores.items():
            m, g, p = evaluate(sc, K, triggers['every_hour'], 'gain', 'pen'); out[f'every_hour_K{K}_{sn}'] = round(1000 * (g - p) / m, 2)
    for tn, hs in triggers.items():
        for sn, sc in scores.items():
            m, g, p = evaluate(sc, 5, hs, 'gain', 'pen'); out[f'{tn}_K5_{sn}'] = dict(per1000=round(1000 * (g - p) / max(m, 1), 2), net=round(g - p, 1), moves=m, share_pct=round(100 * (g - p) / total_late, 3))
    res[vname] = out
# week-block bootstrap on MAIN spec
mv = 'MAIN_gain(standby-empirical)_tau15_pen(last-pump)'; T['gain'] = T[f'gain_{mv}']; T['pen'] = T[f'pen_{mv}']
T['wk'] = pd.factorize(T.thour.dt.to_period('W'))[0]
def per_week(score, K, hours):
    X = T[T.thour.isin(hours)]
    r = X[X.groupby('thour')[score].rank(ascending=False, method='first') <= K]
    Xd = X[X.cap >= 2]; dn = Xd[Xd.groupby('thour')[score].rank(ascending=True, method='first') <= K]
    W = np.arange(T.wk.max() + 1)
    return (r.groupby('wk').gain.sum().reindex(W, fill_value=0) - dn.groupby('wk').pen.sum().reindex(W, fill_value=0)).values, r.groupby('wk').size().reindex(W, fill_value=0).values
comps = {'every_hour_K3: ai - climatology': (('p_full', 3, triggers['every_hour']), ('p_clim', 3, triggers['every_hour'])),
         'every_hour_K3: ai - lr4': (('p_full', 3, triggers['every_hour']), ('p_lr4', 3, triggers['every_hour'])),
         'K5: ai_rule+ai - weather_rule+climatology': (('p_full', 5, triggers['ai_rule_valid90']), ('p_clim', 5, triggers['weather_rule'])),
         'K5: ai_rule+ai - load_rule+ai': (('p_full', 5, triggers['ai_rule_valid90']), ('p_full', 5, triggers['load_rule_valid90'])),
         'K5: ai_rule+ai - weather_rule+ai': (('p_full', 5, triggers['ai_rule_valid90']), ('p_full', 5, triggers['weather_rule']))}
B = {}
for name, (a, b) in comps.items():
    na, ma = per_week(*a); nb, mb = per_week(*b); n = len(na); bs = []
    for _ in range(2000):
        i = rng.integers(0, n, n); bs.append(1000 * na[i].sum() / ma[i].sum() - 1000 * nb[i].sum() / mb[i].sum())
    B[name] = dict(diff=round(1000 * na.sum() / ma.sum() - 1000 * nb.sum() / mb.sum(), 2), ci95=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])
res['bootstrap_main'] = B
json.dump(res, open(f'res2_sim_{TG}.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
T[['g', 'thour', 'p_full', 'p_clim', 'p_lr4', 'late', 'cap', 'wf_temperature_2m', 'wf_precipitation', 'city_load_t', 'gain', 'pen']].to_parquet(f'sim2_main_{TG}.parquet')
