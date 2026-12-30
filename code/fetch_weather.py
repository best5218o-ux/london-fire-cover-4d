"""Hourly weather at five London points from the Open-Meteo archive (UTC)."""
import json, sys, time, urllib.request, pandas as pd
PTS = {'C': (51.507, -0.128), 'N': (51.62, -0.12), 'S': (51.40, -0.12), 'E': (51.52, 0.08), 'W': (51.50, -0.35)}
def fetch(model, a='2021-01-01', b='2026-12-10'):
    out = []
    for p, (la, lo) in PTS.items():
        u = (f'https://archive-api.open-meteo.com/v1/archive?latitude={la}&longitude={lo}&start_date={a}&end_date={b}'
             f'&hourly=temperature_2m,precipitation,wind_gusts_10m&timezone=GMT' + (f'&models={model}' if model else ''))
        for k in range(5):
            try:
                j = json.load(urllib.request.urlopen(u, timeout=120)); break
            except Exception as e:
                print(p, e); time.sleep(65)
        d = pd.DataFrame(j['hourly']); d['time'] = pd.to_datetime(d.time); d['pt'] = p; out.append(d); time.sleep(5)
    return pd.concat(out)
if __name__ == '__main__':
    for m in sys.argv[1:]:
        fetch('' if m == 'best_match' else m).to_parquet(f'raw/weather_{m}.parquet'); print(m, 'done', flush=True)
