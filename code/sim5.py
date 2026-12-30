"""Final replay (v3). Main specification:
- a move is made 15 min into the hour from a two-pump station within 8 km whose two pumps are both uncommitted at the start of the hour;
- gain on the receiving ground's first out-of-ground call after minute 15 = P(on time | first pump on standby, 2021-24) - observed on-time (expected value, can be negative);
- donor loss = extra late probability on calls that took the donor's last free pump.
Baselines: random (20 draws), cell mean, calendar GBM, reactive (fill grounds with no uncommitted own pump, then calendar GBM), LR-4, full model.
Triggers are budget-matched on validation. Week-block bootstrap, 2000 resamples."""
import pandas as pd, numpy as np, json
src = open('sim2.py').read().split("variants = {")[0].replace("test_pred2.parquet", "test_pred2_y_oog_late.parquet").replace("valid_pred2.parquet", "valid_pred2_y_oog_late.parquet")
exec(src)
from numpy.random import default_rng
B = pd.read_parquet('rv/basepred.parquet'); P = pd.read_parquet('panel2.parquet', columns=['g', 'thour', 'g_free'])
T = T.merge(B[['g', 'thour', 'p_cal_only']], on=['g', 'thour']).merge(P, on=['g', 'thour'], how='left')
grounds = sorted(T.g.unique()); hours = np.array(sorted(T.thour.unique())); NG, H = len(grounds), len(hours)
gix = T.g.map({g: i for i, g in enumerate(grounds)}).values; hix = np.searchsorted(hours, T.thour.values)
def grid(v): A = np.zeros((H, NG)); A[hix, gix] = v; return A
S = {'cell_mean': grid(T.p_clim), 'calendar_gbm': grid(T.p_cal_only), 'lr4': grid(T.p_lr4), 'full': grid(T.p_full)}
free = grid(T.g_free); cap = grid(T.cap)[0]
S['reactive'] = 10 * (free <= 0) + S['calendar_gbm']
cen = d.dropna(subset=['Easting_rounded']).groupby('IncidentStationGround')[['Easting_rounded', 'Northing_rounded']].median().loc[grounds].values
dist = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1)) / 1000
def to_grid(s):
    A = np.zeros((H, NG)); ix = s.index
    g = pd.Index(grounds).get_indexer(ix.get_level_values(0)); h = pd.Index(hours).get_indexer(ix.get_level_values(1)); ok = (g >= 0) & (h >= 0)
    A[h[ok], g[ok]] = s.values[ok]; return A
def gain(tau=15, own=False, ev=True, value='standby'):
    q = tst[(tst.out_of_ground == 1) & (tst.min_in_hour >= tau)]
    if own: q = q[q.ownbusy]
    if not ev: q = q[q.late6 == 1]
    q = q.sort_values('t_call').drop_duplicates(['IncidentStationGround', 'thour'])
    p = q.IncidentStationGround.map(on_sb if value == 'standby' else on_in).fillna(sb_pool if value == 'standby' else info['p_on_time_in_ground'])
    v = p - (1 - q.late6) if ev else p
    return to_grid(v.groupby([q.IncidentStationGround, q.thour]).sum())
def simulate(score, K, G, Pn, km=8, idle=True, hs=None):
    out = np.zeros((H, 3))
    for h in (range(H) if hs is None else hs):
        s = score[h]; rec = np.argsort(-s, kind='stable')[:K]; asc = np.argsort(s, kind='stable'); used = set(rec.tolist())
        elig = (cap >= 2) & ((free[h] >= 2) | (not idle))
        for r in rec:
            for j in asc:
                if elig[j] and j not in used and dist[r, j] <= km:
                    used.add(j); out[h, 0] += G[h, r]; out[h, 1] += Pn[h, j]; out[h, 2] += 1; break
    return out
G0, P0 = gain(), to_grid(pen_table(False))
wk = pd.factorize(pd.Series(hours).dt.to_period('W'))[0]; W = wk.max() + 1; rng = default_rng(1); draw = rng.integers(0, W, (2000, W))
def weekly(o): return np.stack([np.bincount(wk, o[:, c], W) for c in range(3)], 1)
def per(o): return round(float(1000 * (o[:, 0].sum() - o[:, 1].sum()) / max(o[:, 2].sum(), 1)), 2)
def boot(a, b):
    A, Bb = weekly(a)[draw].sum(1), weekly(b)[draw].sum(1); f = lambda X: 1000 * (X[:, 0] - X[:, 1]) / X[:, 2]
    x = f(A) - f(Bb); return [round(per(a) - per(b), 2)] + [round(float(v), 2) for v in np.percentile(x, [2.5, 97.5])]
# triggers matched to weather-rule frequency on validation
Vx = V.merge(pd.read_parquet('panel2.parquet', columns=['g', 'thour', 'wf_temperature_2m', 'wf_precipitation']), on=['g', 'thour'], how='left')
Vx['stress'] = (Vx.wf_temperature_2m >= 25) | (Vx.wf_precipitation >= 0.5)
Vh = Vx.groupby('thour').agg(ai=('p_full', 'sum'), load=('city_load_t', 'max'), wx=('stress', 'max')); f = Vh.wx.mean()
thr_ai, thr_load = Vh.ai.quantile(1 - f), Vh.load.quantile(1 - f)
T['stress'] = (T.wf_temperature_2m >= 25) | (T.wf_precipitation >= 0.5)
hr = T.groupby('thour').agg(ai=('p_full', 'sum'), load=('city_load_t', 'max'), wx=('stress', 'max')).loc[hours]
trig = {'every_hour': np.arange(H), 'weather': np.where(hr.wx)[0], 'load': np.where(hr.load >= thr_load)[0], 'model': np.where(hr.ai >= thr_ai)[0]}
res = {'validation_weather_freq': round(float(f), 3), 'thr_ai': round(float(thr_ai), 3), 'thr_load': float(thr_load), 'trigger_hours': {k: len(v) for k, v in trig.items()},
       'late_total': int(T.late.sum()), 'p_on_time_standby': round(float(sb_pool), 3)}
rand = [default_rng(100 + i).random((H, NG)) for i in range(20)]
MAIN = {}
for sn, sc in S.items():
    for K in (3, 5):
        o = simulate(sc, K, G0, P0); MAIN[sn, K] = o
        res[f'main_every_K{K}_{sn}'] = dict(per1000=per(o), net=round(float(o[:, 0].sum() - o[:, 1].sum()), 1), gain=round(float(o[:, 0].sum()), 1), loss=round(float(o[:, 1].sum()), 1), moves=int(o[:, 2].sum()))
    for tn in ('weather', 'load', 'model'):
        m = np.zeros((H, 1)); m[trig[tn]] = 1; o = MAIN[sn, 5] * m; MAIN[sn, tn] = o
        res[f'main_{tn}_K5_{sn}'] = dict(per1000=per(o), net=round(float(o[:, 0].sum() - o[:, 1].sum()), 1), moves=int(o[:, 2].sum()))
for K, tn in ((3, 'every'), (5, 'weather'), (5, 'load'), (5, 'model')):
    v = []
    for r in rand[:20 if K == 3 else 8]: v.append(per(simulate(r, K, G0, P0, hs=None if tn == 'every' else trig[tn])))
    res[f'main_{tn}_K{K}_random'] = dict(per1000=round(float(np.mean(v)), 2), sd=round(float(np.std(v)), 2))
print(json.dumps(res, indent=1), flush=True)
res['boot_every_K3'] = {f'full-{b}': boot(MAIN['full', 3], MAIN[b, 3]) for b in ('cell_mean', 'calendar_gbm', 'reactive', 'lr4')}
res['boot_trig_K5'] = {f'{t}: full-calendar_gbm': boot(MAIN['full', t], MAIN['calendar_gbm', t]) for t in ('weather', 'load', 'model')}
res['boot_trig_K5'].update({'model+full - weather+full': boot(MAIN['full', 'model'], MAIN['full', 'weather']), 'model+full - load+full': boot(MAIN['full', 'model'], MAIN['full', 'load']),
                            'model+full - every+full': boot(MAIN['full', 'model'], MAIN['full', 5])})
sens = {'any_distance': dict(km=999), 'move_30min': dict(G=gain(tau=30)), 'own_pump_committed_only': dict(G=gain(own=True)), 'late_calls_only_credit': dict(G=gain(ev=False)),
        'home_station_value': dict(G=gain(value='in')), 'donor_all_calls': dict(P=to_grid(pen_table(True)))}
for vn, kw in sens.items():
    for sn, sc in {**S, 'random': rand[0]}.items():
        res[f'sens_{vn}_{sn}'] = per(simulate(sc, 3, kw.get('G', G0), kw.get('P', P0), km=kw.get('km', 8)))
json.dump(res, open('res3_sim.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k.startswith(('boot', 'sens'))}, indent=1))
