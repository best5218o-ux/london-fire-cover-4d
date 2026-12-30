"""Export the final replay inputs for the browser version."""
import base64, os
src = open('sim5.py').read().split("rand = [default_rng")[0]; exec(src)
from pyproj import Transformer
lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(cen[:, 0], cen[:, 1])
b = lambda A, t: base64.b64encode(np.asarray(A).astype(t).tobytes()).decode(); sc = lambda A: np.clip(np.round(A * 10000), 0, 65535)
L = np.zeros((H, NG)); L[hix, gix] = T.late.values
nz = lambda A: [[int(h), int(g), round(float(A[h, g]), 4)] for h, g in zip(*np.nonzero(A))]
rn = T.groupby('thour').agg(t=('wf_temperature_2m', 'max'), p=('wf_precipitation', 'max')).loc[hours]
out = dict(grounds=[dict(name=g, lat=round(a, 5), lon=round(o, 5), cap=int(c)) for g, a, o, c in zip(grounds, lat, lon, cap)], hours=[pd.Timestamp(h).strftime('%Y-%m-%d %H:00') for h in hours], scale=10000,
    P=b(sc(S['full']), '<u2'), C=b(sc(S['cell_mean']), '<u2'), Q=b(sc(S['lr4']), '<u2'), K=b(sc(S['calendar_gbm']), '<u2'), R=b(sc(default_rng(100).random((H, NG))), '<u2'), F=b(np.clip(free, 0, 3), 'u1'), L=b(np.clip(L, 0, 255), 'u1'),
    near=[[int(j) for j in np.where((dist[i] <= 8) & (cap >= 2) & (np.arange(NG) != i))[0]] for i in range(NG)], gain=nz(G0), pen=nz(P0), temp=[round(float(x), 1) for x in rn.t], rain=[round(float(x), 2) for x in rn.p],
    load=[int(x) for x in hr.load.fillna(0)], wx=[int(x) for x in hr.wx], aisum=[round(float(x), 4) for x in hr.ai], thr_ai=float(thr_ai), thr_load=float(thr_load), total_late=int(T.late.sum()), version='v3 · 2026-12-22')
json.dump(out, open('replay.json', 'w'), separators=(',', ':')); print(os.path.getsize('replay.json') / 1e6)
