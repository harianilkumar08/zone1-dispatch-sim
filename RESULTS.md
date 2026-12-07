# Results: real OSM cycling routes, 20 seeded days per point

Full tables are in `out/report_console.txt` and `out/results.xlsx`.
Charts: `out/fleet_sweep.png`, `out/fleet_cost.png`, `out/scenario_on_time.png`.

## 1. Which rule?

**Batching + staging wins everywhere:** highest on-time %, fastest deliveries and the
lowest cost per order. At the same fleet size, on-time % is:

| Scenario (fleet) | Nearest rider | Batching | Staging | Hold & combine | **Batching + staging** |
|---|---|---|---|---|---|
| Quiet, 12/h (8 riders) | 84 | 94 | 88 | 79 | **97** |
| Normal, 24/h (14) | 64 | 92 | 70 | 65 | **96** |
| Rain, 31/h at 85% speed (20) | 45 | 84 | 49 | 44 | **95** |
| Christmas peak, 48/h (30) | 80 | 97 | 85 | 84 | **99** |

- **Batching is the big lever.** It adds 9 to 39 points over nearest rider, and the gain is
  largest when riders are scarce.
- **Staging adds 3 to 6 points on its own.** Combined with batching it adds another 3 to 11,
  which is real but secondary.
- **Hold & combine is the weakest rule.** It holds orders but then still uses only idle
  riders. Batching captures the same pairing opportunities without waiting.

## 2. How many riders for 95% on-time?

These are rider counts for the whole 10:00–20:00 day. The fleet is sized for the busiest
hour, so the busiest hour is what sets these numbers.

| | Quiet 12/h | Normal 24/h | Rain | Christmas 48/h |
|---|---|---|---|---|
| **Batching + staging** | **8** | **14** | **21** | **26** |
| Batching | 9 | 15 | 25 | 29 |
| Nearest rider | 10 | 18 | 28 | 34 |
| Margin/order at that fleet (B+S) | £14.1 | £15.5 | £14.1 | £16.0 |

- **Moving from nearest rider to batching + staging saves about 20–25% of riders:** 4 riders
  on a normal day and 7–8 at Christmas or in rain.
- **On-time falls off a cliff below these numbers.** On a normal day it is about 96% with
  14 riders, 74% with 12 and 30% with 10. Two riders short is a disaster rather than a
  small dip, so staff a rider or two above the line.

## 3. When things go wrong (normal day, 14 riders, Batching + staging)

| Disruption | On-time | Change |
|---|---|---|
| Baseline | 96% | |
| Rain 13:00–16:00 | 61% | −35 pts |
| Demand ×2, 17:00–18:00 | 67% | −29 pts |
| 2 riders offline at 14:00 | 83% | −13 pts |

- Batching + staging stays the best rule in every disruption, and it recovers best from
  riders going offline.
- Nearest rider drops to 28–49% in the same cases.
- A fleet sized at the 95% line has no slack for rain or a surge. Keep 2–4 on-call riders
  for those days.

## Recommendation

- **Use batching + staging.**
- **Fleet:** 14 riders on a normal 24-order/hour day, 21 when it rains, 26–28 at Christmas
  peak and 8 on a quiet day. Add 1–2 on top as a buffer.
- **Hourly shifts:** these counts assume one fleet for the whole 10:00–20:00 day. Staffing
  by the hour (more riders at lunch and from 17:00) would cut cost further. The simulator
  doesn't model that yet.

**What could change the answer:**

- **Real rider speed.** On-time is very sensitive to it. Real streets made every rule need
  about 1.5× the riders the old straight-line model suggested. Calibrate `bike_kmh`,
  `junction_s` and `signal_s` against your own GPS traces first.
- **Shop prep time.** 5–10 min is assumed. Slow boutiques eat the 60 minutes.
- **Hand-over time.** Hotels and concierge desks can take longer than the 2 min assumed.
- **Where your demand really comes from.** The area weights are guesses.
- **Wider deadlines or two-order bags.** Batching gets stronger if either is allowed.

## Re-check of the earlier prototype numbers (`dispatch_sim.py`)

| Claim | Verdict |
|---|---|
| "Batching about 94% vs nearest 61% at 48/h, 16 riders" | **Reproduces in direction, not precisely.** With 8 seeds the CIs are ±9 to ±18 points. With 30 seeds: 95.2% vs 63.8%, a paired gap of +31.5 ± 5.7 points. |
| "Staging added almost nothing when riders were busy" | **Holds** in the prototype (+1.0 ± 1.6 at peak). In the new model, demand-aware staging is worth +3 to 6 points alone and up to +11 with batching. |
| "Holding only helped with a hold of 6+ minutes" | **Does not hold.** At peak, gains over nearest rider were +8 points at 2 min, +15 at 4 and +16 at 6 (30 seeds). The returns flatten after about 4 min. |

Bugs or biases in the prototype that this version fixes:

- **Undelivered orders were left out of on-time.** No effect on those runs, but a trap.
- **Traffic noise was not shared across rules,** which adds noise to comparisons.
- **Cost per order was really "time of the last delivery".**
- **Batching could make an already-assigned order late** to fit a new one.
- **Hold pairing ignored prep time, deadlines and when a rider would actually arrive.**
- **Staging used fixed weights** and never moved a rider once it had a hub.
- **The 4-hour flat-demand window and straight-line travel overstated how few riders are needed.**

## Assumptions and things not done

- **Travel times** use real OSM cycling streets, with legal contraflow (4,730 edges) and
  junction and signal delays. There are no turn restrictions and no live traffic.
  Calibration: Covent Garden to Harrods ≈ 20 min, Bond St to Bank ≈ 25 min.
  - Points snap to the nearest of 2,622 anchors on a 150 m grid, a mean error of about 0.9 min.
  - A point in the Thames can snap to the far bank.
- **The fleet is fixed all day,** with no hourly shifts or breaks. Riders are paid until
  the last delivery, so the cost figures are upper bounds.
- **Cost includes riders only,** at £15/hour all-in (an assumption). There are no refunds
  for late orders and no failed-delivery attempts.
- **Rider offline:** the rider is stuck 15 min, then delivers the parcels already on the
  bike. Orders not yet collected are reassigned.
- **Rain speed** is set when a leg starts. A leg does not slow down if rain starts mid-ride.
- **The order mix** (pickup clusters and drop spread) is synthetic, not real Shopify data.
  Plug real order history into `gen_orders` when you have it.
- **Not built: a local OSRM server.** osmnx plus precomputed matrices was fast enough
  (under 1 µs per lookup).
