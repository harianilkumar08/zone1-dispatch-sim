"""
Orders: a non-homogeneous Poisson process with a time-of-day profile.

gen_orders(cfg, seed) is deterministic in (cfg, seed), so every dispatch rule
sees exactly the same orders, prep times and per-leg traffic noise.
"""
import math

import numpy as np

from .config import AREAS, BOX, MIN_TRIP_KM, PICKUP_SPREAD_KM, PROFILES, RainEvent, SpikeEvent
from .routing import xy


class Order:
    __slots__ = ("id", "t", "px", "py", "dx", "dy", "ready", "deadline", "pa", "da",
                 "noise_p", "noise_d",            # traffic factor on the leg to pickup / to drop
                 "assigned", "picked", "delivered", "rider", "batched")

    def __init__(self, **k):
        for s in self.__slots__:
            setattr(self, s, k.get(s))

    @property
    def parea(self):
        return AREAS[self.pa][0]

    @property
    def darea(self):
        return AREAS[self.da][0]

    @property
    def pickup(self):
        return (self.px, self.py)

    @property
    def drop(self):
        return (self.dx, self.dy)

    def clone(self):
        o = Order(**{s: getattr(self, s) for s in self.__slots__})
        o.assigned = o.picked = o.delivered = o.rider = None
        o.batched = False
        return o

    def __repr__(self):
        return f"Order({self.id}, t={self.t:.1f})"


def _profile_fn(cfg):
    prof = PROFILES[cfg.profile]
    hours = sorted(prof)
    hs = np.array(hours, float)
    vs = np.array([prof[h] for h in hours], float)
    grid = cfg.open_hour + np.linspace(0, cfg.hours, 241)
    mean = float(np.mean(np.interp(grid, hs, vs)))

    def f(t_min):
        return float(np.interp(cfg.open_hour + t_min / 60.0, hs, vs)) / mean
    return f


def rain_windows(cfg):
    if cfg.rain:
        return [(-1e9, 1e9)]
    return [(e.start, e.end) for e in cfg.events if isinstance(e, RainEvent)]


def raining(cfg, t):
    for a, b in rain_windows(cfg):
        if a <= t < b:
            return True
    return False


def demand_rate(cfg, t, _pf=None):
    """Orders per minute at sim minute t."""
    pf = _pf or _profile_fn(cfg)
    lam = cfg.rate / 60.0 * pf(t)
    if raining(cfg, t):
        lam *= cfg.rain_demand
    for e in cfg.events:
        if isinstance(e, SpikeEvent) and e.start <= t < e.end:
            lam *= e.mult
    return lam


def gen_orders(cfg, seed):
    rng = np.random.default_rng(seed)
    pf = _profile_fn(cfg)
    T = cfg.hours * 60.0
    grid = np.arange(0.0, T + 1.0, 1.0)
    lam_max = max(demand_rate(cfg, t, pf) for t in grid) * 1.001
    pw = np.array([a[3] for a in AREAS], float); pw /= pw.sum()
    dw = np.array([a[4] for a in AREAS], float); dw /= dw.sum()
    orders, t = [], 0.0
    while True:
        t += rng.exponential(1.0 / lam_max)
        if t >= T:
            break
        if rng.random() * lam_max > demand_rate(cfg, t, pf):   # thinning
            continue
        while True:
            pa = int(rng.choice(len(AREAS), p=pw))
            da = int(rng.choice(len(AREAS), p=dw))
            px, py = xy(*AREAS[pa][1:3])
            px += rng.normal(0, PICKUP_SPREAD_KM); py += rng.normal(0, PICKUP_SPREAD_KM)
            dx, dy = xy(*AREAS[da][1:3])
            dx += rng.normal(0, AREAS[da][5]); dy += rng.normal(0, AREAS[da][5])
            px = min(max(px, 0.1), BOX[0] - 0.1); py = min(max(py, 0.1), BOX[1] - 0.1)
            dx = min(max(dx, 0.1), BOX[0] - 0.1); dy = min(max(dy, 0.1), BOX[1] - 0.1)
            if math.hypot(px - dx, py - dy) >= MIN_TRIP_KM:
                break
        prep = rng.uniform(cfg.prep_lo, cfg.prep_hi)
        n1, n2 = rng.lognormal(0.0, cfg.noise_sigma, 2)
        orders.append(Order(id=len(orders), t=t, px=px, py=py, dx=dx, dy=dy, ready=t + prep,
                            deadline=t + cfg.sla, pa=pa, da=da,
                            noise_p=float(np.clip(n1, cfg.noise_lo, cfg.noise_hi)),
                            noise_d=float(np.clip(n2, cfg.noise_lo, cfg.noise_hi)),
                            batched=False))
    return orders
