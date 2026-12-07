"""
Simulation engine: riders moving through time in small steps, driven by a DispatchRule.

Rider stages
  idle        standing still, nothing to do
  reposition  riding to a staging hub (can be interrupted by a new job)
  travel      riding to the next stop on its route (committed: not interrupted)
  wait        at the shop, waiting for the order to be packed
  service     collecting at the shop / handing over at the door
  offline     gone for the day (OfflineEvent)

Within a step each rider's clock advances exactly through stage changes, so a
rider is only ever in one place and a 3-minute ride never takes "a step too long".
"""
import bisect
import math
import random

import numpy as np

from .config import AREAS, OfflineEvent
from .orders import raining
from .routing import xy

IDLE, REPOS, TRAVEL, WAIT, SERVICE, OFFLINE = "idle", "reposition", "travel", "wait", "service", "offline"
EPS = 1e-9


def stop_xy(stop):
    k, o = stop
    return (o.px, o.py) if k == "P" else (o.dx, o.dy)


class Leg:
    """One ride from a to b along a polyline, taking `dur` minutes from t0."""
    __slots__ = ("pts", "cum", "t0", "dur", "nominal_end", "km", "dest")

    def __init__(self, pts, t0, dur, nominal, km):
        self.pts = pts
        cum = [0.0]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.hypot(x1 - x0, y1 - y0))
        self.cum = cum
        self.t0, self.dur, self.nominal_end, self.km = t0, max(dur, 1e-6), t0 + nominal, km
        self.dest = pts[-1]

    @property
    def end(self):
        return self.t0 + self.dur

    def frac(self, t):
        return min(1.0, max(0.0, (t - self.t0) / self.dur))

    def point_at(self, t):
        total = self.cum[-1]
        if total <= EPS:
            return self.pts[-1]
        s = self.frac(t) * total
        i = min(max(bisect.bisect_right(self.cum, s) - 1, 0), len(self.pts) - 2)
        seg = self.cum[i + 1] - self.cum[i]
        u = 0.0 if seg <= EPS else (s - self.cum[i]) / seg
        (x0, y0), (x1, y1) = self.pts[i], self.pts[i + 1]
        return (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)


class Rider:
    def __init__(self, i, x, y):
        self.id, self.x, self.y = i, x, y
        self.route = []          # list of ("P"|"D", order)
        self.stage = IDLE
        self.leg = None
        self.svc = 0.0           # service minutes left
        self.target = None       # staging target (x, y)
        self.hub = None          # staging hub index
        self.km = 0.0
        self.busy = 0.0          # minutes with at least one order assigned
        self.online_min = 0.0    # minutes on shift
        self.retiring = False    # going offline once parcels on board are delivered
        self.stall_until = -1.0
        self.track = []          # (t, x, y, stage) samples, only if Sim(track=True)

    @property
    def pos(self):
        return (self.x, self.y)

    @property
    def n_orders(self):
        return len({o.id for _, o in self.route})

    @property
    def active(self):
        return self.stage != OFFLINE and not self.retiring


class Sim:
    """One simulated day for one dispatch rule."""

    def __init__(self, cfg, rule, orders, router, seed=0, track=False):
        self.cfg, self.rule, self.router, self.seed = cfg, rule, router, seed
        self.label = rule.name
        self.orders = [o.clone() for o in orders]
        self.now, self.next_i = 0.0, 0
        self.arrived = []
        self.track = track
        self.log = []            # (now, rider_id, [order ids], planned ETAs) for every assignment
        self.T = cfg.hours * 60.0
        # identical start positions for every rule: near the boutique clusters
        r0 = np.random.default_rng(seed + 99)
        pw = np.array([a[3] for a in AREAS], float); pw /= pw.sum()
        self.riders = []
        for i in range(cfg.riders):
            a = AREAS[int(r0.choice(len(AREAS), p=pw))]
            x, y = xy(*a[1:3])
            self.riders.append(Rider(i, x + r0.normal(0, .4), y + r0.normal(0, .4)))
        self.events = sorted([e for e in cfg.events if isinstance(e, OfflineEvent)], key=lambda e: e.time)
        self.ev_rng = random.Random(seed * 7919 + 13)
        self.offline_log = []
        rule.attach(self)

    # ------------------------------------------------------------------ planning helpers
    def speed(self, t):
        return self.cfg.rain_speed if raining(self.cfg, t) else 1.0

    def tt(self, a, b, t=None):
        """Planner's travel time in minutes (no noise) at the speed prevailing at t (default now)."""
        return self.router.tt(a, b) / self.speed(self.now if t is None else t)

    def active_riders(self):
        return [r for r in self.riders if r.active]

    def idle_riders(self):
        return [r for r in self.riders if r.active and not r.route]

    def unassigned(self):
        return [o for o in self.arrived if o.assigned is None]

    def eta(self, r, route, now):
        """Planned completion time of every stop of `route` if rider r follows it from now.

        If route starts with the stop r is already committed to, the plan respects it.
        Returns {(kind, order_id): time}.
        """
        c, out = self.cfg, {}
        t, pos, start = now, r.pos, 0
        if r.stall_until > now:
            t = r.stall_until
        if route and r.route and r.stage in (TRAVEL, WAIT, SERVICE) and route[0] is r.route[0]:
            k, o = route[0]
            if r.stage == TRAVEL:
                lg = r.leg                       # remaining ride: nominal pace for the distance left
                left = (1.0 - lg.frac(now)) * (lg.nominal_end - lg.t0)
                t = max(t, lg.nominal_end, now + left)
                t = (max(t, o.ready) + c.pick_svc) if k == "P" else t + c.drop_svc
            elif r.stage == WAIT:
                t = max(t, o.ready) + c.pick_svc
            else:
                t = t + r.svc                                      # t > now only while stalled
            out[(k, o.id)] = t
            pos, start = stop_xy(route[0]), 1
        for st in route[start:]:
            k, o = st
            p = stop_xy(st)
            t += self.tt(pos, p)
            t = (max(t, o.ready) + c.pick_svc) if k == "P" else t + c.drop_svc
            pos = p
            out[(k, o.id)] = t
        return out

    def locked(self, r):
        """Number of leading stops of r.route that may not be reordered (the one being worked on)."""
        return 1 if (r.route and r.stage in (TRAVEL, WAIT, SERVICE)) else 0

    # ------------------------------------------------------------------ actions
    def assign(self, r, route, now, plan=None):
        assert r.active, "assigning to an inactive rider"
        lk = self.locked(r)
        assert route[:lk] == r.route[:lk], "rule tried to reorder a committed stop"
        new = list({o.id: o for _, o in route if o.assigned is None}.values())   # P and D: once each
        r.route = list(route)
        for o in new:
            o.assigned, o.rider = now, r.id
        if r.stage in (IDLE, REPOS):
            r.target, r.hub = None, None
        self.log.append((now, r.id, [o.id for o in new], plan if plan is not None else self.eta(r, r.route, now)))

    def set_target(self, r, target, hub=None):
        """Staging: send an idle rider towards target (x, y)."""
        if r.route or not r.active:
            return
        r.hub, r.target = hub, target

    def _start_leg(self, r, t, dest, noise):
        a = r.pos
        nominal = self.router.tt(a, dest) / self.speed(t)
        pts = self.router.path(a, dest) if self.cfg.paths else [a, dest]
        pts = [a] + list(pts[1:-1]) + [dest]
        r.leg = Leg(pts, t, nominal * noise, nominal, self.router.km(a, dest))

    def _abort_leg(self, r, t):
        f = r.leg.frac(t)
        r.x, r.y = r.leg.point_at(t)
        r.km += r.leg.km * f
        r.leg = None

    def _offline(self, ev, now):
        cands = [r for r in self.riders if r.active]
        k = min(ev.n_riders, len(cands))
        for r in sorted(self.ev_rng.sample(cands, k), key=lambda r: r.id):
            head = r.route[0] if r.route else None
            freed = [o for kk, o in r.route if kk == "P"]          # not collected yet: give back
            if r.stage in (TRAVEL, REPOS):
                self._abort_leg(r, now)                            # stops where it is
            # parcels already on the bike still have to be delivered by this rider
            r.route = [(kk, o) for kk, o in r.route if kk == "D" and o.picked is not None]
            if not (r.stage == SERVICE and head is not None and head[0] == "D"):
                r.stage, r.svc = IDLE, 0.0                         # a hand-over in progress finishes
            r.retiring, r.target, r.hub = True, None, None
            r.stall_until = now + ev.stall
            for o in freed:
                o.assigned, o.rider = None, None
            self.offline_log.append((now, r.id, [o.id for o in freed]))
            if freed:
                self.rule.requeue(freed, now)

    # ------------------------------------------------------------------ movement
    def advance(self, r, now):
        c = self.cfg
        t, end = now, now + c.dt
        if r.stage != OFFLINE:
            r.online_min += c.dt
            if r.route:
                r.busy += c.dt
        for _ in range(50):
            if t >= end - EPS:
                break
            if r.stall_until > t:
                t = min(end, r.stall_until)
                continue
            st = r.stage
            if st == OFFLINE:
                break
            if st == IDLE:
                if r.route:
                    k, o = r.route[0]
                    self._start_leg(r, t, stop_xy(r.route[0]), o.noise_p if k == "P" else o.noise_d)
                    r.stage = TRAVEL
                elif r.retiring:
                    r.stage = OFFLINE
                    break
                elif r.target is not None and math.hypot(r.target[0] - r.x, r.target[1] - r.y) > 0.02:
                    self._start_leg(r, t, r.target, 1.0)
                    r.stage = REPOS
                else:
                    r.target = None
                    break
            elif st == REPOS:
                if r.route or r.target is None or r.target != r.leg.dest:
                    self._abort_leg(r, t)
                    r.stage = IDLE
                    continue
                if r.leg.end <= end:
                    t = r.leg.end
                    r.x, r.y = r.leg.dest
                    r.km += r.leg.km
                    r.leg, r.target, r.stage = None, None, IDLE
                else:
                    t = end
            elif st == TRAVEL:
                if r.leg.end <= end:
                    t = r.leg.end
                    r.x, r.y = r.leg.dest
                    r.km += r.leg.km
                    r.leg = None
                    k, o = r.route[0]
                    if k == "P":
                        r.stage = WAIT
                    else:
                        r.stage, r.svc = SERVICE, c.drop_svc
                else:
                    t = end
            elif st == WAIT:
                o = r.route[0][1]
                if t >= o.ready - EPS:
                    r.stage, r.svc = SERVICE, c.pick_svc
                else:
                    t = min(end, o.ready)
            elif st == SERVICE:
                use = min(r.svc, end - t)
                r.svc -= use
                t += use
                if r.svc <= EPS:
                    k, o = r.route.pop(0)
                    if k == "P":
                        o.picked = t
                        on_board = [ob for kk, ob in r.route if kk == "D" and ob is not o and ob.picked is not None]
                        if on_board:
                            o.batched = True
                            for ob in on_board:
                                ob.batched = True
                    else:
                        o.delivered = t
                    r.stage = IDLE
        if r.leg is not None and r.stage in (TRAVEL, REPOS):
            r.x, r.y = r.leg.point_at(end)
        if self.track:
            r.track.append((end, r.x, r.y, r.stage))

    # ------------------------------------------------------------------ main loop
    def step(self):
        now = self.now
        while self.events and self.events[0].time <= now + EPS:
            self._offline(self.events.pop(0), now)
        while self.next_i < len(self.orders) and self.orders[self.next_i].t <= now + EPS:
            o = self.orders[self.next_i]
            self.arrived.append(o)
            self.rule.on_order(o, now)
            self.next_i += 1
        self.rule.dispatch(now)
        self.rule.reposition(now)
        for r in self.riders:
            self.advance(r, now)
        self.now = now + self.cfg.dt

    def done(self):
        return (self.now >= self.T and self.next_i >= len(self.orders)
                and all(o.delivered is not None for o in self.orders))

    def run(self):
        limit = self.T + self.cfg.drain
        while not self.done() and self.now < limit:
            self.step()
        return self.metrics()

    # ------------------------------------------------------------------ results
    def shift_end(self):
        last = max([o.delivered for o in self.orders if o.delivered is not None], default=self.T)
        return max(self.T, last)

    def metrics(self):
        c = self.cfg
        n_all = len(self.orders)
        done = [o for o in self.orders if o.delivered is not None]
        d = np.array([o.delivered - o.t for o in done]) if done else np.array([np.nan])
        on_time = sum(1 for o in done if o.delivered - o.t <= c.sla + EPS)
        end = self.shift_end()
        paid_h = sum(min(r.online_min, end) for r in self.riders) / 60.0
        cost = paid_h * c.rider_cost_h
        online = sum(r.online_min for r in self.riders)
        return dict(
            orders=n_all,
            undelivered=n_all - len(done),
            on_time=100.0 * on_time / max(1, n_all),          # undelivered count as late
            avg_min=float(np.nanmean(d)),
            p50_min=float(np.nanpercentile(d, 50)),
            p90_min=float(np.nanpercentile(d, 90)),
            max_min=float(np.nanmax(d)),
            avg_late_min=float(np.mean([max(0.0, o.delivered - o.deadline) for o in done])) if done else 0.0,
            util=100.0 * sum(r.busy for r in self.riders) / max(1e-9, online),
            km_per_order=sum(r.km for r in self.riders) / max(1, n_all),
            batched=100.0 * sum(1 for o in done if o.batched) / max(1, n_all),
            rider_cost_per_order=cost / max(1, len(done)),          # per order actually delivered
            margin_per_order=c.price - cost / max(1, len(done)),
            shift_h=end / 60.0,
        )

    def live_stats(self):
        """Running numbers for the scoreboard (orders not yet late are not counted against)."""
        c, now = self.cfg, self.now
        done = [o for o in self.arrived if o.delivered is not None]
        overdue = sum(1 for o in self.arrived if o.delivered is None and now - o.t > c.sla)
        judged = len(done) + overdue
        ok = sum(1 for o in done if o.delivered - o.t <= c.sla + EPS)
        online = sum(r.online_min for r in self.riders)
        paid_h = online / 60.0
        return dict(
            on_time=100.0 * ok / judged if judged else 100.0,
            avg_min=float(np.mean([o.delivered - o.t for o in done])) if done else 0.0,
            delivered=len(done),
            waiting=len(self.unassigned()),
            util=100.0 * sum(r.busy for r in self.riders) / online if online else 0.0,
            cost_per_order=paid_h * c.rider_cost_h / len(done) if done else float("nan"),
        )
