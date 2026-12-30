import pandas as pd, numpy as np, lightgbm as lgb, json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
P = pd.read_parquet('panel2.parquet')
tr = (P.thour < '2025-01-01').values; va = ((P.thour >= '2025-01-01') & (P.thour < '2025-07-01')).values; te = (P.thour >= '2025-07-01').values
CAL = ['gid', 'hour', 'dow', 'month']
WXc = ['wf_precipitation', 'wf_temperature_2m', 'wf_wind_gusts_10m', 'wf_rain3', 'wf_rain24']
WXo = ['wo_precipitation', 'wo_temperature_2m']
OPS = ['city_load_t', 'busy', 'cap', 'g_free', 'g_n_l1', 'g_n_l3', 'g_n_l24', 'g_late_l1', 'g_late_l3', 'g_late_l24', 'g_flood_l3',
       'c_n_l1', 'c_n_l3', 'c_flood_l1', 'c_flood_l3', 'c_late_l1', 'c_late_l3']
P['wkend'] = (P.dow >= 5).astype(int)
gb = P.groupby('g', sort=False)
params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=2, seed=1)
def fit(X, y, cols):
    b = lgb.train(params, lgb.Dataset(X.loc[tr, cols], y[tr], categorical_feature=['gid']), 2000,
                  valid_sets=[lgb.Dataset(X.loc[va, cols], y[va], categorical_feature=['gid'])], callbacks=[lgb.early_stopping(50, verbose=False)])
    return b, b.predict(X.loc[te, cols], num_iteration=b.best_iteration)
metr = lambda yt, p: dict(auc=round(roc_auc_score(yt, p), 4), ap=round(average_precision_score(yt, p), 4), brier=round(brier_score_loss(yt, p), 5))
res = {'n': dict(train=int(tr.sum()), valid=int(va.sum()), test=int(te.sum()), grounds=int(P.gid.nunique()))}
store = {}
import sys
TG = sys.argv[1] if len(sys.argv) > 1 else 'y_any_late'
for target in [TG]:
    for h in [1]:
        X = P.copy()
        y = gb[target].shift(-(h - 1)).fillna(0).astype(int).values
        for c in WXc + ['hour', 'dow', 'month']:      # calendar and weather of the target hour (weather = perfect-forecast proxy)
            X[c] = gb[c].shift(-(h - 1))
        X['wkend'] = (X.dow >= 5).astype(float)
        cl = pd.Series(y[tr]).groupby([X.loc[tr, 'gid'].values, X.loc[tr, 'hour'].values, X.loc[tr, 'wkend'].values]).mean().rename('clim')
        X = X.join(cl, on=['gid', 'hour', 'wkend']); X['clim'] = X.clim.fillna(y[tr].mean())
        key = f'{target}_h{h}'; R = {'base_rate_train': round(float(y[tr].mean()), 4), 'base_rate_test': round(float(y[te].mean()), 4)}
        R['climatology'] = metr(y[te], X.loc[te, 'clim']); preds = {'clim': X.loc[te, 'clim'].values}
        for name, cols in {'weather': CAL + WXc + WXo, 'operations': CAL + OPS, 'full': CAL + WXc + WXo + OPS}.items():
            b, p = fit(X, y, cols); R['gbm_' + name] = metr(y[te], p) | {'iters': b.best_iteration}; preds[name] = p
            if name == 'full' and h == 1: R['importance_gain'] = dict(sorted(zip(cols, map(float, b.feature_importance('gain'))), key=lambda t: -t[1])[:12])
        if h == 1:
            for nm, cols in {'lr2_clim_load': ['clim', 'city_load_t'], 'lr4': ['clim', 'city_load_t', 'c_late_l3', 'g_free']}.items():
                Z = X[cols].fillna(0); mu, sd = Z[tr].mean(), Z[tr].std() + 1e-9
                lr = LogisticRegression(max_iter=500).fit(((Z[tr] - mu) / sd).values[::2], y[tr][::2])
                p = lr.predict_proba(((Z[te] - mu) / sd).values)[:, 1]; R[nm] = metr(y[te], p); preds[nm] = p
            inc = P.loc[te, 'y_inc'].values == 1
            R['conditional_on_incident'] = {k: round(roc_auc_score(y[te][inc], v[inc]), 4) for k, v in preds.items()}
            R['n_incident_hours_test'] = int(inc.sum())
            T = P.loc[te, ['g', 'thour', 'gid', 'y_late' if False else 'late', 'oog_late', 'n', 'city_load_t', 'cap', 'wf_precipitation', 'wf_temperature_2m']].copy()
            for k, v in preds.items(): T['p_' + k] = v
            T['y'] = y[te]
            if True:
                # week-block bootstrap of AUC differences
                wk = pd.factorize(T.thour.dt.to_period('W'))[0]; ix = pd.Series(np.arange(len(T))).groupby(wk).indices; W = list(ix)
                rng = np.random.default_rng(5); diffs = {'full-clim': [], 'full-lr4': [], 'full-weather': [], 'operations-weather': []}
                for _ in range(200):
                    rows = np.concatenate([ix[w] for w in rng.choice(W, len(W))]); yt = T.y.values[rows]
                    a = {k: roc_auc_score(yt, T['p_' + k].values[rows]) for k in ['full', 'clim', 'lr4', 'weather', 'operations']}
                    diffs['full-clim'].append(a['full'] - a['clim']); diffs['full-lr4'].append(a['full'] - a['lr4'])
                    diffs['full-weather'].append(a['full'] - a['weather']); diffs['operations-weather'].append(a['operations'] - a['weather'])
                R['auc_diff_ci95'] = {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in diffs.items()}
                T['dec'] = pd.qcut(T.p_full, 10, labels=False, duplicates='drop')
                R['calibration_full'] = T.groupby('dec').agg(pred=('p_full', 'mean'), obs=('y', 'mean')).round(4).to_dict('list')
                T['rk'] = T.groupby('thour').p_full.rank(ascending=False, method='first')
                for k in ['clim', 'weather', 'lr4', 'full']:
                    rk = T.groupby('thour')['p_' + k].rank(ascending=False, method='first')
                    R['capture_' + k] = {K: round(float(T.late[rk <= K].sum() / T.late.sum()), 4) for K in [3, 5, 10]}
                T.to_parquet(f'test_pred2_{target}.parquet')
                # validation-period predictions for trigger thresholds (no look-ahead)
                V = P.loc[va, ['g', 'thour']].copy(); b, _ = fit(X, y, CAL + WXc + WXo + OPS); V['p_full'] = b.predict(X.loc[va, CAL + WXc + WXo + OPS], num_iteration=b.best_iteration)
                V['city_load_t'] = P.loc[va, 'city_load_t'].values; V.to_parquet(f'valid_pred2_{target}.parquet')
        res[key] = R; print(key, json.dumps({k: v for k, v in R.items() if k not in ('importance_gain', 'calibration_full')}, default=float))
json.dump(res, open(f'res2_model_{TG}.json', 'w'), indent=1, default=float)
