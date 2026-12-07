# Zone 1 one-hour delivery: dispatch simulator

![Live comparison of the five rules](out/live_view.png)

**Results summary: [RESULTS.md](RESULTS.md)** · Full-day video: [out/compare_normal_day.mp4](out/compare_normal_day.mp4)

Tests which rider-allocation rule works best for a 60-minute luxury fashion delivery
service in London Zone 1, on real OpenStreetMap cycling routes. You can also watch the
rules compete live on the same orders.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Needs Python 3.9+. No system ffmpeg is needed, because `imageio-ffmpeg` bundles one for MP4 export.

The repo includes the processed Zone 1 cycling network (`data/osm_net.npz`, 20 MB), so no
download is needed. On the first run, and whenever the travel-time settings change, it builds
the travel-time matrix once, which takes about 90 seconds. After that the router loads in under
half a second and needs no network. If `osm_net.npz` is deleted, the network is
re-downloaded from OpenStreetMap (about 4 minutes).

The results in `out/` (CSV, `results.xlsx`, charts, `compare_normal_day.mp4`) come from the
full 20-seed run, so they can be read without running anything.

## Run

| Command | What it does |
|---|---|
| `.venv/bin/python sim.py --live` | Live window: 5 rules side by side, scoreboard, controls |
| `.venv/bin/python sim.py --save out/compare.mp4 --scenario peak --speed 3` | Same animation saved as MP4 |
| `.venv/bin/python sim.py --report` | 20 seeded days per configuration: tables, stress tests, fleet sweeps, charts, CSV and Excel (about 5 min on 8 cores) |
| `.venv/bin/python sim.py --report --quick` | Smoke run of the report (about 15 s) |
| `.venv/bin/python -m pytest -q tests` | Correctness tests (about 10 s) |

Options:

- `--scenario quiet|normal|rain|peak`
- `--riders N`, `--rate ORDERS_PER_HOUR`, `--rain` to override the scenario
- `--seed N` (live and video), `--seeds N` (report)
- `--router auto|osm|straight`
- `--hold MIN`
- `--speed SIM_MIN_PER_FRAME`

**Which router is in use** is printed at start-up, shown on the live scoreboard (green for
OSM, amber for the fallback) and written at the top of the report. `auto` uses OSM when its
cache or the network is available. Otherwise it falls back to straight-line distance × 1.36
at 12.9 km/h (calibrated to match OSM on average) and says so loudly.

### Live window controls

- Play/Pause, Restart, Seed box and Next seed.
- Speed slider, in sim minutes per frame. It applies immediately.
- Riders and Orders/hour sliders, a Rain checkbox and scenario buttons. Each change restarts the run.
- **Rider offline**: the same rider drops out in all five simulations at the same moment.

Rider colours:

- blue: idle
- orange: 1 order
- purple: 2 orders
- grey: offline

Map markers:

- red square: order waiting for a rider
- green triangle: drop-off
- dashed circle: staging hub, sized by current demand

## The five rules (`dispatch/rules.py`)

| Rule | What it does |
|---|---|
| Nearest rider | Oldest order first. The idle rider who can reach the shop soonest takes it, one job at a time. |
| Batching | Cheapest insertion into any rider's route, idle or busy. At most 2 orders per bike. The stop a rider is working on is never moved. An insertion is **forbidden** if it would make another order on that route miss its deadline. |
| Staging at hubs | Nearest rider, plus idle riders ride to boutique hubs in proportion to a **rolling** demand estimate (30-min half-life, with a small prior from the static weights). |
| Hold & combine | Holds each order up to 6 min to find a partner. The pair must save rider time, delay neither customer by more than 9 min, and meet both deadlines with prep time included. Then the nearest idle rider takes it. |
| Batching + staging | Batching and staging together. |

**Adding a rule:** subclass `DispatchRule`, implement `dispatch(now)` (call
`self.sim.assign(rider, route, now)`) and add the class to `RULES`. Set `staged = True`
to get hub staging.

## Changing the assumptions

Every assumption is a named setting in **`dispatch/config.py`**:

| Group | Settings |
|---|---|
| Fleet and demand | riders, orders/hour, time-of-day profile (`PROFILES`: weekday, christmas), trading hours 10:00–20:00 |
| Travel | cruise 16 km/h; 3 s per junction; 8 s per traffic signal; road-type factors in `routing_osm.py`; per-leg traffic noise (lognormal, σ 0.18) |
| Weather | rain = ×0.85 speed and ×1.3 demand |
| Shop and door | shop prep 5–10 min, 2 min at the shop, 2 min at the door |
| Promise and money | 60-min promise, £15/rider-hour, £25 fee |
| Batching | 2 orders per bike, 3-min planning safety margin |
| Hold & combine | hold 6 min, max extra 9 min, min saving 4 min |
| Staging | half-life 30 min |
| Scenarios | `SCENARIOS` |
| Disruptions | `STRESS` (rain window, demand spike, riders offline) |

`Cfg(riders=12, ...)` overrides any of them in code.

## Project layout

| Path | Contents |
|---|---|
| `sim.py` | Command line |
| `dispatch/config.py` | All assumptions, scenarios, stress tests |
| `dispatch/orders.py` | Seeded Poisson orders with a time-of-day profile, rain and spikes; per-leg traffic noise is drawn per order so every rule sees identical noise |
| `dispatch/engine.py` | Riders, movement, events (rider offline), metrics |
| `dispatch/rules.py` | The five rules and the demand-aware `HubStager` |
| `dispatch/routing.py` | Router interface and straight-line fallback |
| `dispatch/routing_osm.py` | OpenStreetMap cycling router: legal contraflow, junction and signal delays, anchor-matrix lookups |
| `dispatch/report.py` | Multi-seed report, sweeps, charts, exports |
| `dispatch/live.py` | Live window and MP4 export |
| `tests/` | Invariants: no pickup before ready, no teleporting, every order delivered, batching never breaks a feasible deadline, determinism, demand rates, metrics |
| `out/` | Report outputs (CSV, `results.xlsx`, PNG charts, MP4) |

## Metrics

| Metric | Definition |
|---|---|
| On-time % | Orders delivered within 60 min of ordering. **Undelivered orders count as late.** |
| Rider cost per order | Riders × hours paid (from opening until the last delivery) × £/h ÷ orders delivered |
| Margin | £25 − rider cost per order. Excludes the boutique's goods margin, refunds for late orders, and platform costs. |
| Utilisation | Share of shift time with at least one order assigned |
| Batch % | Orders that shared the bike with another parcel |
