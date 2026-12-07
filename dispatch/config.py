"""
Every assumption in the simulator lives in this file.

Change a number here (or pass an override, e.g. Cfg(riders=12)) and every mode
(--live, --report, --save, tests) picks it up.
"""
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple

# --------------------------------------------------------------------------
# Geography: local km grid, origin at the south-west corner of the map
# --------------------------------------------------------------------------
KM_LAT, KM_LON = 111.2, 69.3          # km per degree at London's latitude
ORIGIN = (51.484, -0.205)             # lat, lon of the map's south-west corner
BOX = (9.2, 6.2)                      # km east, km north: roughly all of Zone 1

# name, lat, lon, pickup weight (boutique clusters), drop weight (customers), drop spread km
AREAS = [
    ("Seven Dials / Covent Garden", 51.5136, -0.1269, 22, 9, 0.55),
    ("Mayfair / Bond St", 51.5120, -0.1480, 20, 12, 0.65),
    ("Soho / Regent St", 51.5133, -0.1360, 13, 8, 0.50),
    ("Knightsbridge / Sloane St", 51.5012, -0.1600, 12, 10, 0.70),
    ("Marylebone", 51.5205, -0.1527, 8, 9, 0.65),
    ("Belgravia", 51.4985, -0.1520, 3, 8, 0.55),
    ("South Kensington", 51.4960, -0.1740, 3, 7, 0.60),
    ("Paddington / Bayswater edge", 51.5154, -0.1755, 1, 8, 0.60),
    ("Holborn / Bloomsbury", 51.5200, -0.1200, 3, 8, 0.65),
    ("City / Barbican", 51.5170, -0.0950, 2, 10, 0.80),
    ("Shoreditch / Spitalfields edge", 51.5230, -0.0790, 4, 4, 0.50),
    ("South Bank / Southwark", 51.5040, -0.1000, 1, 6, 0.70),
    ("Westminster / Victoria", 51.4970, -0.1350, 2, 8, 0.70),
]
PICKUP_SPREAD_KM = 0.25               # boutiques scatter this far around a cluster centre
MIN_TRIP_KM = 0.6                     # no pointless 200 m jobs

# Thames centre line (lat, lon), west to east, for drawing only
THAMES = [(51.4780, -0.1900), (51.4805, -0.1735), (51.4823, -0.1665), (51.4851, -0.1491),
          (51.4874, -0.1272), (51.4945, -0.1236), (51.5008, -0.1218), (51.5085, -0.1165),
          (51.5098, -0.1043), (51.5085, -0.0943), (51.5079, -0.0877), (51.5055, -0.0754),
          (51.5040, -0.0700)]

# --------------------------------------------------------------------------
# Demand shape: relative order intensity by clock hour (start of hour -> value).
# Values are rescaled so the average over the trading day is 1.0, i.e. `rate`
# is the average orders/hour and the busiest hour is rate * max(profile).
# --------------------------------------------------------------------------
PROFILES = {
    # lunchtime bump and a stronger after-work peak
    "weekday": {10: 0.55, 11: 0.80, 12: 1.15, 13: 1.20, 14: 0.95, 15: 0.90,
                16: 1.00, 17: 1.20, 18: 1.35, 19: 0.90, 20: 0.90},
    # December: busy all afternoon, very strong late-afternoon/evening gift rush
    "christmas": {10: 0.60, 11: 0.85, 12: 1.05, 13: 1.10, 14: 1.05, 15: 1.10,
                  16: 1.20, 17: 1.35, 18: 1.40, 19: 1.00, 20: 1.00},
    "flat": {h: 1.0 for h in range(0, 25)},
}


# --------------------------------------------------------------------------
# Disruption events (used by scenarios, --report stress tests and the live view)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RainEvent:
    start: float               # sim minutes after opening
    end: float


@dataclass(frozen=True)
class SpikeEvent:
    start: float
    end: float
    mult: float = 2.0          # demand multiplier during the spike


@dataclass(frozen=True)
class OfflineEvent:
    time: float                # sim minutes after opening
    n_riders: int = 1          # how many riders drop out
    stall: float = 15.0        # minutes the rider is stuck before finishing parcels already on the bike


@dataclass
class Cfg:
    # ---- fleet and demand -------------------------------------------------
    riders: int = 14
    rate: float = 24.0             # average orders per hour across Zone 1 (dry weather)
    profile: str = "weekday"       # key into PROFILES
    open_hour: float = 10.0        # clock time of minute 0 (10:00)
    hours: float = 10.0            # length of the order window (10:00-20:00)

    # ---- travel ------------------------------------------------------------
    router: str = "auto"           # "osm" | "straight" | "auto" (osm if available, else straight)
    bike_kmh: float = 16.0         # cruising speed on a clear road (OSM routing)
    junction_s: float = 3.0        # OSM: average seconds lost per intersection passed
    signal_s: float = 8.0          # OSM: extra average seconds lost per traffic signal
    #   -> Covent Garden to Harrods ~19.8 min door to door (4 km of road), in line with bike journey planners
    straight_kmh: float = 12.9     # straight-line fallback: average speed incl. junctions (calibrated to OSM)...
    detour: float = 1.36           # ...and road distance / straight-line distance (OSM median)
    noise_sigma: float = 0.18      # per-leg traffic noise: lognormal sigma on travel time
    noise_lo: float = 0.65         # clamp on the noise factor
    noise_hi: float = 1.60

    # ---- weather ------------------------------------------------------------
    rain: bool = False             # rain all day
    rain_speed: float = 0.85       # riders move at 85% speed in rain
    rain_demand: float = 1.30      # and 30% more people order

    # ---- shop and door --------------------------------------------------------
    prep_lo: float = 5.0           # shop takes 5-10 min to pack an order
    prep_hi: float = 10.0
    pick_svc: float = 2.0          # minutes to collect from the shop
    drop_svc: float = 2.0          # minutes to hand over at the door / hotel concierge

    # ---- promise and money ------------------------------------------------------
    sla: float = 60.0              # delivered within 60 min of ordering
    safety: float = 3.0            # planners aim to finish this far before the deadline
    rider_cost_h: float = 15.0     # GBP per rider hour, all-in (assumption)
    price: float = 25.0            # GBP delivery fee per order

    # ---- batching --------------------------------------------------------------
    max_batch: int = 2             # most orders on one bike at once
    rider_w: float = 1.0           # value of a rider-minute vs a customer-minute

    # ---- hold & combine ------------------------------------------------------------
    hold: float = 6.0              # max minutes to hold an order looking for a partner
    release_slack: float = 32.0    # release early if fewer minutes than this to the deadline
    max_extra: float = 9.0         # pairing may add at most this many minutes for either customer
    min_save: float = 4.0          # and must save at least this many rider-minutes
    pair_radius: float = 1.5       # km between the two pickups
    pair_buffer: float = 10.0      # minutes allowed for a rider to reach the first pickup

    # ---- staging ---------------------------------------------------------------------
    stage_halflife: float = 30.0   # rolling demand estimate: half-life in minutes
    stage_prior: float = 4.0       # pseudo-orders of prior (static weights) blended in
    stage_every: float = 1.0       # re-plan idle rider positions every N minutes
    stage_min_hub_w: float = 2.0   # areas with pickup weight >= this are candidate hubs

    # ---- disruptions ------------------------------------------------------------------
    events: Tuple = ()             # RainEvent / SpikeEvent / OfflineEvent instances

    # ---- simulation mechanics ----------------------------------------------------------
    dt: float = 0.25               # simulation step, minutes
    drain: float = 240.0           # extra minutes allowed after closing to finish deliveries
    paths: bool = False            # follow street geometry when drawing (live view only)

    def with_(self, **k):
        return replace(self, **k)


# --------------------------------------------------------------------------
# Scenarios. `rate` is dry-weather demand; rain multiplies it by rain_demand.
# --------------------------------------------------------------------------
SCENARIOS = {
    "quiet": dict(rate=12, riders=8, profile="weekday", rain=False),
    "normal": dict(rate=24, riders=14, profile="weekday", rain=False),
    "rain": dict(rate=24, riders=20, profile="weekday", rain=True),
    "peak": dict(rate=48, riders=30, profile="christmas", rain=False),
}

# Stress tests applied on top of the "normal" scenario in --report
STRESS = {
    "baseline": (),
    "rain 13:00-16:00": (RainEvent(180, 360),),
    "demand x2 17:00-18:00": (SpikeEvent(420, 480, 2.0),),
    "2 riders offline at 14:00": (OfflineEvent(240, 2, 15.0),),
}


def scenario_cfg(name: str, **override) -> Cfg:
    return Cfg(**{**SCENARIOS[name], **override})
