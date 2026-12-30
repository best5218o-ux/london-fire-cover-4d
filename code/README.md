# Heat, lost local cover, and late fire-engine arrival in London, 2021-2026 - code

Python 3.11+; pandas, pyarrow, numpy, lightgbm, scikit-learn, pyfixest, matplotlib, pyproj, python-calamine. 8 GB RAM.

1. Download from the London Datastore into `raw/`: Incident Records (2018-2023 and 2024 onwards, xlsx) and Mobilisation Records (2021-2024 and 2025 onwards, csv). Convert the two xlsx files to `raw/inc18.parquet` and `raw/inc24.parquet` (`pandas.read_excel(..., engine="calamine").to_parquet(...)`).
2. `mkdir -p rv fig3`; `python fetch_weather.py ecmwf_ifs era5`; `python align_weather.py`
3. `python build2.py` (incident table, fleet load) -> `decomp2.py` -> `panel2.py`
4. `python model2.py` (any late arrival, leads 1/3/6); `python model3.py y_oog_late` (decision target); `python base_cal.py` (calendar-only model)
5. Value model and rolling replay (Sections 4.3 and 5): `mkdir dv`; `python dv1.py` (constants, distances); `python dv4.py` (quarter-hour features); `python dv5.py`; `python dv11.py` (final fits); `python sim10tune.py` then `python sim10tune.py reactive` (thresholds, January-June 2025); `python sim10test.py` (test period); `python sim10b.py` (equal pump-hours, sensitivity); `python dv10.py` (Fig. 3). `dv6.py` and `sim9.py` are read by the others and are not run directly.
   `sim2.py`-`sim8.py` hold the earlier hourly replay and the location benchmark (`sim7.py`).
6. `python extra2.py; python extra3.py; python robust3.py; python era5_robust.py; python extra4.py; python extra5.py` (delay codes, subgroups, missing make-up pumps, ERA5, cell fixed effects, effects in seconds)
7. `python impute.py 15 NumPumpsAttending` and `python impute.py 15 PumpCount` (also with 5 and 30; uses `stations.csv`, supplied): imputation of pumps missing from the mobilisation file (Section 3.1)
8. `python figs3.py`, then `python figs10.py` (Figs. 3 and 4); `python export3.py` (browser data)

The folder `replay4d/` holds the scripts that prepare the data of the 4D replay (run in the order st, roads, raster, dem, wxbake, blds, day, moves) and its page source.

Before step 4's `model3.py`, nothing else is needed; `sim2.py` is read by `sim5.py` for shared definitions and is not run directly.
Data: London Fire Brigade, Open Government Licence v2; weather via Open-Meteo (CC BY 4.0). Buildings and roads: Overture Maps Foundation, ODbL (c) OpenStreetMap contributors and others. Imagery: Copernicus Sentinel-2, modified 2026; Esri World Imagery is loaded live by the page and not redistributed. Terrain: Mapzen terrain tiles on AWS.
