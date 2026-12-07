"""
Dispatch rules. Each is a class with the same interface, so adding one is:

    class MyRule(DispatchRule):
        name = "My rule"
        def dispatch(self, now):
            for o in self.take_pending():          # orders not yet given to a rider
                ...
                self.sim.assign(rider, [("P", o), ("D", o)], now)   # or keep it: self.pending.append(o)

and add it to RULES at the bottom. Set `staged = True` to get hub staging for free.

Interface used by the engine
  attach(sim)              called once when the day starts
  on_order(order, now)     a customer just ordered
  requeue(orders, now)     orders handed back (their rider went offline)
  dispatch(now)            every step: give orders to riders via sim.assign(...)
  reposition(now)          every step: move idle riders (staging) via sim.set_target(...)
"""
import math

import numpy as np

from .config import AREAS
from .engine import stop_xy
from .routing import xy


# --------------------------------------------------------------------------
# Demand-aware staging
# --------------------------------------------------------------------------
class HubStager:
    """Keeps idle riders spread over the pickup hubs in proportion to *recent* demand.

    Demand per hub is an exponentially-weighted count of orders picked up there
    (half-life cfg.stage_halflife minutes) plus a small prior from the static
    area weights so the first hour is sensible. Every cfg.stage_every minutes the
    idle riders are split across hubs by those shares; riders keep their hub unless
    it is clearly over-staffed, and unassigned riders go to the nearest under-staffed hub.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.hub_area = [i for i, a in enumerate(AREAS) if a[3] >= cfg.stage_min_hub_w]
        self.hubs = [xy(*AREAS[i][1:3]) for i in self.hub_area]
        w = np.array([AREAS[i][3] for i in self.hub_area], float)
        self.prior = w / w.sum() * cfg.stage_prior
        self.counts = np.zeros(len(self.hubs))
        self.t_counts = 0.0
        self.last = -1e9
        self.k = math.log(2.0) / cfg.stage_halflife
        # every area maps to its nearest hub
        self.area_hub = {}
        for i, a in enumerate(AREAS):
            p = xy(*a[1:3])
            self.area_hub[i] = min(range(len(self.hubs)),
                                   key=lambda h: math.hypot(p[0] - self.hubs[h][0], p[1] - self.hubs[h][1]))

    def _decay_to(self, t):
        if t > self.t_counts:
            self.counts *= math.exp(-self.k * (t - self.t_counts))
            self.t_counts = t

    def observe(self, o):
        self._decay_to(o.t)
        self.counts[self.area_hub[o.pa]] += 1.0

    def shares(self, now):
        self._decay_to(now)
        w = self.prior + self.counts
        return w / w.sum()

    def update(self, sim, now):
        if now - self.last < self.cfg.stage_every - 1e-9:
            return
        self.last = now
        idle = sim.idle_riders()
        if not idle:
            return
        quota = self.shares(now) * len(idle)
        count = np.zeros(len(self.hubs))
        for r in idle:
            if r.hub is not None:
                count[r.hub] += 1
        # release riders from clearly over-staffed hubs (farthest from it first)
        for h in range(len(self.hubs)):
            while count[h] > quota[h] + 0.75:
                mine = [r for r in idle if r.hub == h]
                r = max(mine, key=lambda r: math.hypot(r.x - self.hubs[h][0], r.y - self.hubs[h][1]))
                r.hub = None
                count[h] -= 1
        # send riders without a hub to the nearest under-staffed one
        for r in sorted(idle, key=lambda r: r.id):
            if r.hub is not None:
                continue
            deficit = quota - count
            cand = [h for h in range(len(self.hubs)) if deficit[h] > 0.25] or [int(np.argmax(deficit))]
            h = min(cand, key=lambda h: sim.tt(r.pos, self.hubs[h]) - 3.0 * deficit[h])
            sim.set_target(r, self.hubs[h], h)
            count[h] += 1


# --------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------
class DispatchRule:
    name = "base"
    staged = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.pending = []
        self.stager = HubStager(cfg) if self.staged else None
        self.sim = None

    def attach(self, sim):
        self.sim = sim

    def on_order(self, o, now):
        if self.stager:
            self.stager.observe(o)
        self.accept(o, now)

    def accept(self, o, now):
        self.pending.append(o)

    def requeue(self, orders, now):
        self.pending.extend(orders)
        self.pending.sort(key=lambda o: o.t)

    def take_pending(self):
        p, self.pending = self.pending, []
        return p

    def dispatch(self, now):
        raise NotImplementedError

    def reposition(self, now):
        if self.stager:
            self.stager.update(self.sim, now)


# --------------------------------------------------------------------------
# 1. Nearest rider
# --------------------------------------------------------------------------
class NearestRider(DispatchRule):
    """Oldest waiting order first; the idle rider who can reach the shop soonest takes it.
    One job at a time: busy riders are never considered."""
    name = "Nearest rider"

    def dispatch(self, now):
        sim = self.sim
        idle = sim.idle_riders()
        for o in self.take_pending():
            if not idle:
                self.pending.append(o)
                continue
            r = min(idle, key=lambda r: sim.tt(r.pos, o.pickup))
            sim.assign(r, [("P", o), ("D", o)], now)
            idle.remove(r)


# --------------------------------------------------------------------------
# 2. Batching (cheapest insertion)
# --------------------------------------------------------------------------
class Batching(DispatchRule):
    """Every new order is inserted into the rider route (idle or busy) where it costs least:
        cost = extra customer-minutes + rider_w * extra rider-minutes.
    Hard rules: at most cfg.max_batch orders on a route; the stop a rider is
    already working on is never moved; an insertion is forbidden if it would make
    any order already on that route miss its (deadline - safety) when it was going
    to make it, or make an already-late order later. Among allowed insertions the
    new order's own lateness is minimised first, then cost. If nothing is allowed
    (everyone full) the order waits for the next step."""
    name = "Batching"

    def best_insertion(self, r, o, now):
        c, sim, base = self.cfg, self.sim, r.route
        lock = sim.locked(r)
        old = sim.eta(r, base, now) if base else {}
        old_d = {oid: t for (k, oid), t in old.items() if k == "D"}
        old_sum = sum(old_d.values())
        old_fin = max(old.values()) if old else now
        targets = {ob.id: ob.deadline - c.safety for k, ob in base if k == "D"}
        best, n = None, len(base)
        for i in range(lock, n + 1):
            for j in range(i + 1, n + 2):
                route = base[:i] + [("P", o)] + base[i:]
                route = route[:j] + [("D", o)] + route[j:]
                times = sim.eta(r, route, now)
                ok = True
                for oid, t_old in old_d.items():
                    t_new = times[("D", oid)]
                    tgt = targets[oid]
                    if (t_old <= tgt + 1e-9 and t_new > tgt + 1e-9) or (t_old > tgt + 1e-9 and t_new > t_old + 1e-9):
                        ok = False
                        break
                if not ok:
                    continue
                t_me = times[("D", o.id)]
                late = max(0.0, t_me - (o.deadline - c.safety))
                new_sum = sum(t for (k, _), t in times.items() if k == "D")
                cost = (new_sum - old_sum) + c.rider_w * (max(times.values()) - old_fin)
                key = (round(late, 3), cost)
                if best is None or key < best[0]:
                    best = (key, route, times)
        return best

    def dispatch(self, now):
        sim = self.sim
        for o in self.take_pending():
            best = None
            for r in sim.active_riders():
                if r.n_orders + 1 > self.cfg.max_batch:
                    continue
                cand = self.best_insertion(r, o, now)
                if cand and (best is None or cand[0] < best[0]):
                    best = (cand[0], cand[1], cand[2], r)
            if best:
                sim.assign(best[3], best[1], now, plan=best[2])
            else:
                self.pending.append(o)


# --------------------------------------------------------------------------
# 3. Staging at hubs (nearest rider + demand-aware staging)
# --------------------------------------------------------------------------
class Staging(NearestRider):
    """Nearest rider, but idle riders ride to the busy pickup hubs in proportion
    to a rolling estimate of recent demand."""
    name = "Staging at hubs"
    staged = True


# --------------------------------------------------------------------------
# 4. Hold & combine
# --------------------------------------------------------------------------
class HoldCombine(DispatchRule):
    """Each order is held up to cfg.hold minutes looking for a partner order to share
    a bike (released early if fewer than cfg.release_slack minutes remain to the
    deadline). A pair is accepted only if it saves >= cfg.min_save rider-minutes,
    delays neither customer by more than cfg.max_extra minutes versus going alone,
    and both still make the deadline if a rider reaches the first shop within
    cfg.pair_buffer minutes. Pairs and singles then go to the nearest idle rider."""
    name = "Hold & combine"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pool = []     # held orders
        self.units = []    # ready-to-dispatch routes, oldest first

    def accept(self, o, now):
        self.pool.append(o)

    def requeue(self, orders, now):
        for o in sorted(orders, key=lambda o: o.t):
            self.units.append([("P", o), ("D", o)])
        self.units.sort(key=lambda u: min(o.t for _, o in u))

    def _simulate(self, seq, start):
        """Walk a stop sequence from its first stop at time `start`; returns (finish, {id: drop time})."""
        c, sim = self.cfg, self.sim
        t, pos, done = start, stop_xy(seq[0]), {}
        for k, o in seq:
            p = stop_xy((k, o))
            t += sim.tt(pos, p)
            t = (max(t, o.ready) + c.pick_svc) if k == "P" else t + c.drop_svc
            pos = p
            if k == "D":
                done[o.id] = t
        return t, done

    def pair_options(self, a, b, now):
        c = self.cfg
        s0 = now + c.pair_buffer
        solo = {}
        for o in (a, b):
            fin, _ = self._simulate([("P", o), ("D", o)], s0)
            solo[o.id] = fin
        solo_ride = {o.id: self.sim.tt(o.pickup, o.drop) + c.pick_svc + c.drop_svc for o in (a, b)}
        seqs = [[("P", a), ("P", b), ("D", a), ("D", b)], [("P", a), ("P", b), ("D", b), ("D", a)],
                [("P", b), ("P", a), ("D", a), ("D", b)], [("P", b), ("P", a), ("D", b), ("D", a)]]
        best = None
        for s in seqs:
            fin, done = self._simulate(s, s0)
            extra = max(done[a.id] - solo[a.id], done[b.id] - solo[b.id])
            saved = solo_ride[a.id] + solo_ride[b.id] - (fin - s0)
            on_time = all(done[o.id] <= o.deadline - c.safety for o in (a, b))
            if extra <= c.max_extra and saved >= c.min_save and on_time and (best is None or saved > best[0]):
                best = (saved, s)
        return best

    def dispatch(self, now):
        c, sim = self.cfg, self.sim
        rel = [o for o in self.pool if now - o.t >= c.hold - 1e-9 or (o.deadline - now) < c.release_slack]
        used = set()
        for a in sorted(rel, key=lambda o: o.t):
            if a.id in used:
                continue
            best = None
            for b in self.pool:
                if b.id == a.id or b.id in used or math.hypot(a.px - b.px, a.py - b.py) > c.pair_radius:
                    continue
                opt = self.pair_options(a, b, now)
                if opt and (best is None or opt[0] > best[0]):
                    best = (opt[0], opt[1], b)
            if best:
                used |= {a.id, best[2].id}
                self.units.append(best[1])
            else:
                used.add(a.id)
                self.units.append([("P", a), ("D", a)])
        self.pool = [o for o in self.pool if o.id not in used]
        idle = sim.idle_riders()
        rem = []
        for u in self.units:
            if not idle:
                rem.append(u)
                continue
            first = stop_xy(u[0])
            r = min(idle, key=lambda r: sim.tt(r.pos, first))
            sim.assign(r, u, now)
            idle.remove(r)
        self.units = rem


# --------------------------------------------------------------------------
# 5. Batching + staging
# --------------------------------------------------------------------------
class BatchingStaging(Batching):
    name = "Batching + staging"
    staged = True


RULES = [NearestRider, Batching, Staging, HoldCombine, BatchingStaging]


def make_rules(cfg, rules=None):
    return [R(cfg) for R in (rules or RULES)]
