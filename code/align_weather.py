"""UTC -> London local time; precipitation (sum over the PRECEDING hour) shifted to the hour in which it fell."""
import pandas as pd
w = pd.read_parquet('raw/weather_ecmwf_ifs.parquet').sort_values(['pt', 'time'])
w['precipitation'] = w.groupby('pt').precipitation.shift(-1)
w['time'] = w.time.dt.tz_localize('UTC').dt.tz_convert('Europe/London').dt.tz_localize(None)
g = w.groupby(['pt', 'time'])[['temperature_2m', 'precipitation', 'wind_gusts_10m']].mean()
full = pd.MultiIndex.from_product([sorted(w.pt.unique()), pd.date_range(w.time.min(), w.time.max(), freq='h')], names=['pt', 'time'])
g.reindex(full).groupby('pt').ffill().reset_index().to_parquet('raw/weather_local_aligned.parquet')
