# London fire cover in 4D

Three real days of London Fire Brigade records, replayed to the second on real roads, 1.94 million buildings, terrain, and hourly weather.

**Open: https://best5218o-ux.github.io/london-fire-cover-4d/** (no sign-in or installation; add `?lang=ko` for Korean, `?low` for slower devices)

- Follow a recorded pump from its station to the call.
- See which station grounds had no pump left at any minute.
- Switch to the model's risk for the next hour and move idle pumps under three rules. The result is recomputed in the browser with the procedure used in the paper.
- `replay/` covers all 11,688 test hours. `code/` (also `code.zip`) holds the code for the analysis and the replay.

Companion to: Kim, Y., "Heat, lost local cover, and late fire-engine arrival in London, 2021–2026: open-data evidence and a coming-hour warning for standby moves."

## What is recorded and what is drawn

Mobilization, arrival, and departure times are recorded values. Positions between them follow a route computed on the road network. Return trips are not recorded and are given the outbound travel time. Dwelling calls are published to the nearest 50 m. Smoke and flame only mark fire calls. The open files omit pumps requested after the first dispatch and some whole incidents, and do not say whether a pump was staffed.

## Data

London Fire Brigade incident and mobilisation records (Open Government Licence v2) · Overture Maps 2026-12-16 buildings and roads (ODbL, © OpenStreetMap contributors and others) · Copernicus Sentinel-2, July 29, 2026 · Mapzen terrain tiles on AWS · Open-Meteo, ECMWF IFS (CC BY 4.0) · Esri World Imagery is loaded live and not redistributed. three.js is under the MIT License (`lib/LICENSE`).
