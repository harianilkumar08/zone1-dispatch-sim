"""Correctness tests for the Zone 1 dispatch simulator (straight-line router: fast, deterministic)."""
import math
import os

import numpy as np
import pytest

from conftest import CONFIGS, EPS, HOURS, checked_runs
from dispatch import (Cfg, OfflineEvent, RainEvent, SpikeEvent, Sim, gen_orders, make_sims, run_day,
                      scenario_cfg)
from dispatch.engine import IDLE, OFFLINE, TRAVEL
from dispatch.orders import Order, _profile_fn, demand_rate
from dispatch.routing import StraightRouter
from dispatch.rules import RULES, Batching, BatchingStaging, NearestRider

BATCHING = ("Batching", "Batching + staging")


# ====================================================================== 1. timing
def test_pickup_and_delivery_times(runs):
    for ch in runs:
        c = ch.sim.cfg
        for o in ch.sim.orders:
            if o.assigned is not None:
                assert o.assigned >= o.t - EPS, (ch.sim.label, o.id)
            if o.picked is not None:
                assert o.picked >= o.ready + c.pick_svc - EPS, (ch.sim.label, o.id, o.picked, o.ready)
                assert o.picked >= o.t + c.pick_svc - EPS
            if o.delivered is not None:
                assert o.picked is not None, (ch.sim.label, o.id)
                assert o.delivered >= o.picked + c.drop_svc - EPS, (ch.sim.label, o.id)
                assert o.delivered > o.t


# ====================================================================== 2. physics / bookkeeping
def test_no_teleporting(runs):
    for ch in runs:
        c = ch.sim.cfg
        # fastest possible crow-flies speed: road speed / detour / smallest noise factor (rain only slows)
        vmax = c.straight_kmh / 60.0 / c.detour / c.noise_lo
        lim = vmax * c.dt * 1.0001 + 1e-9
        for r in ch.sim.riders:
            assert len(r.track) > 0
            prev = ch.start[r.id]
            for (t, x, y, st) in r.track:
                d = math.hypot(x - prev[0], y - prev[1])
                assert d <= lim, (ch.sim.label, r.id, t, d, lim)
                prev = (x, y)


def test_route_bookkeeping_every_step(runs):
    """Each order on at most one rider's route, each stop at most once, <= max_batch orders per bike,
    P before D, picked/delivered orders off the route: checked after every simulation step."""
    for ch in runs:
        assert not ch.violations, (ch.sim.label, ch.violations[:5])


def test_every_stop_visited_once_and_in_order(runs):
    for ch in runs:
        for o in ch.sim.orders:
            if o.delivered is not None:
                assert o.picked < o.delivered
                assert o.rider is not None


# ====================================================================== 3. completion / offline
def test_all_orders_delivered_with_adequate_fleet(runs):
    # the "rain" scenario (10 riders, ~31 orders/h at 85% speed) is deliberately over capacity:
    # on-time falls to 20-40% and a 240-minute drain is not always enough, so it is not checked here
    if runs[0].sim.cfg.rain:
        pytest.skip("rain scenario is over capacity")
    for ch in runs:
        m = ch.sim.metrics()
        assert m["undelivered"] == 0, (ch.sim.label, ch.sim.cfg.events, m["undelivered"])


def test_offline_event_frees_and_retires_riders():
    for seed in (0, 1):
        for ch in checked_runs("stress", seed):
            sim = ch.sim
            assert len(sim.offline_log) == 3, sim.label
            gone = {}
            for t, rid, freed in sim.offline_log:
                gone[rid] = t
                for oid in freed:
                    o = sim.orders[oid]
                    assert o.delivered is not None, (sim.label, oid)
                    assert o.rider != rid, (sim.label, oid, "freed order delivered by the rider who left")
            assert len(gone) == 3                                   # distinct riders
            for rid, t in gone.items():
                r = sim.riders[rid]
                assert r.stage == OFFLINE and not r.route and not r.active, (sim.label, rid, r.stage)
                # no new jobs after going offline
                assert not [e for e in sim.log if e[1] == rid and e[0] > t - EPS and e[2]], (sim.label, rid)
                # an offline rider does not move after its last delivery
                last = [p for p in r.track if p[0] > t + sim.cfg.events[2].stall + 60]
                assert len({(round(x, 9), round(y, 9)) for _, x, y, _ in last}) <= 1
            # the rest of the fleet keeps working
            assert sim.metrics()["undelivered"] == 0


def test_offline_rider_mid_pickup_and_with_parcel_on_board():
    """Construct the two awkward cases directly: rider waiting at a shop and rider carrying a parcel."""
    cfg = Cfg(router="straight", riders=3, hours=1.0, events=(OfflineEvent(0.0, 1, 5.0),))
    router = StraightRouter(cfg)
    a = Order(id=0, t=0.0, px=3.0, py=3.0, dx=4.0, dy=3.0, ready=8.0, deadline=60.0, pa=0, da=0,
              noise_p=1.0, noise_d=1.0, batched=False)
    b = Order(id=1, t=0.0, px=3.0, py=3.0, dx=3.0, dy=4.5, ready=0.0, deadline=60.0, pa=0, da=0,
              noise_p=1.0, noise_d=1.0, batched=False)
    sim = Sim(cfg, Batching(cfg), [], router, seed=0, track=True)
    a, b = a.clone(), b.clone()
    sim.orders = [a, b]
    victim = sim.riders[0]
    victim.x, victim.y = 3.0, 3.0
    # b already on board, a waiting at the shop
    b.assigned, b.rider, b.picked = 0.0, 0, 0.0
    a.assigned, a.rider = 0.0, 0
    victim.route = [("P", a), ("D", a), ("D", b)]
    victim.stage = "wait"
    sim.arrived = [a, b]
    sim.ev_rng.sample = lambda pop, k: [victim]
    sim.step()
    assert not victim.active and victim.route == [("D", b)]
    assert a.assigned is not None and a.rider != 0          # given to another rider at once
    for _ in range(400):
        sim.step()
    assert a.delivered is not None and b.delivered is not None
    assert b.delivered >= 5.0 + cfg.drop_svc - EPS          # stall first, then delivers its parcel
    assert victim.stage == OFFLINE


# ====================================================================== 4. batching keeps deadlines
def _batching_sim(n_riders=2):
    cfg = Cfg(router="straight", riders=n_riders, hours=1.0)
    sim = Sim(cfg, Batching(cfg), [], StraightRouter(cfg), seed=0)
    return cfg, sim


def _order(i, p, d, t=0.0, ready=0.0, deadline=60.0):
    return Order(id=i, t=t, px=p[0], py=p[1], dx=d[0], dy=d[1], ready=ready, deadline=deadline,
                 pa=0, da=0, noise_p=1.0, noise_d=1.0, batched=False)


def _setup_tight(deadline_slack):
    """Rider at (2,2) carrying o1 east to (4,2); new order o2: shop north at (2,3), customer at (4,3)."""
    cfg, sim = _batching_sim(2)
    r, far = sim.riders
    r.x, r.y = 2.0, 2.0
    far.x, far.y = 8.5, 5.8
    o1 = _order(1, (2.0, 2.0), (4.0, 2.0))
    o1.assigned, o1.rider, o1.picked = 0.0, r.id, 0.0
    r.route = [("D", o1)]
    direct = sim.eta(r, r.route, 0.0)[("D", 1)]
    o1.deadline = direct + cfg.safety + deadline_slack
    o2 = _order(2, (2.0, 3.0), (4.0, 3.0))
    sim.arrived = [o1, o2]
    return cfg, sim, r, far, o1, o2


def test_best_insertion_prefers_detour_when_deadline_loose():
    cfg, sim, r, far, o1, o2 = _setup_tight(deadline_slack=30.0)
    key, route, times = sim.rule.best_insertion(r, o2, 0.0)
    assert route.index(("P", o2)) < route.index(("D", o1))  # cheapest: collect o2 first


def test_best_insertion_never_breaks_a_tight_deadline():
    cfg, sim, r, far, o1, o2 = _setup_tight(deadline_slack=1.0)
    # the interleaved plan would make o1 late...
    bad = [("P", o2), ("D", o1), ("D", o2)]
    assert sim.eta(r, bad, 0.0)[("D", 1)] > o1.deadline - cfg.safety
    # ...so best_insertion must pick something that keeps it on time
    key, route, times = sim.rule.best_insertion(r, o2, 0.0)
    assert times[("D", 1)] <= o1.deadline - cfg.safety + 1e-9
    assert route[0] == ("D", o1)


def test_dispatch_keeps_existing_order_on_time_across_riders():
    for slack in (0.5, 1.0, 5.0):
        cfg, sim, r, far, o1, o2 = _setup_tight(deadline_slack=slack)
        sim.rule.pending = [o2]
        sim.rule.dispatch(0.0)
        assert o2.assigned is not None
        plan = sim.eta(r, r.route, 0.0)
        assert plan[("D", 1)] <= o1.deadline - cfg.safety + 1e-9


def test_best_insertion_does_not_make_late_order_later():
    cfg, sim, r, far, o1, o2 = _setup_tight(deadline_slack=-5.0)   # o1 already going to be late
    t_before = sim.eta(r, r.route, 0.0)[("D", 1)]
    key, route, times = sim.rule.best_insertion(r, o2, 0.0)
    assert times[("D", 1)] <= t_before + 1e-9


def test_best_insertion_respects_locked_stop():
    cfg, sim, r, far, o1, o2 = _setup_tight(deadline_slack=30.0)
    r.stage = TRAVEL
    sim._start_leg(r, 0.0, o1.drop, 1.0)
    key, route, times = sim.rule.best_insertion(r, o2, 0.0)
    assert route[0] == ("D", o1)


def test_batching_assignments_keep_planned_deadlines(runs):
    """For every Batching assignment that adds an order to a rider who already had orders:
    each existing order planned on time just before (re-planned at that moment) is still planned
    on time, and none planned late gets later."""
    for ch in runs:
        if ch.sim.label not in BATCHING:
            continue
        c = ch.sim.cfg
        n = 0
        for now, rid, old_route, old_plan, new_route, new_plan in ch.pre:
            if not old_route:
                continue
            for k, o in old_route:
                if k != "D":
                    continue
                n += 1
                tgt = o.deadline - c.safety
                t0, t1 = old_plan[("D", o.id)], new_plan[("D", o.id)]
                if t0 <= tgt + 1e-9:
                    assert t1 <= tgt + 1e-9, (ch.sim.label, now, rid, o.id, t0, t1, tgt)
                else:
                    assert t1 <= t0 + 1e-9, (ch.sim.label, now, rid, o.id, t0, t1)
        assert n > 0, "no batching insertions exercised"


def test_batching_log_replay(runs):
    """Same check from sim.log alone, using each rider's previous logged plan. A breach is only
    acceptable if traffic noise had already pushed that order late before the new insertion."""
    for ch in runs:
        if ch.sim.label not in BATCHING:
            continue
        c, sim = ch.sim.cfg, ch.sim
        prev = {}
        pre = {(e[0], e[1]): e for e in ch.pre}
        for now, rid, new_ids, plan in sim.log:
            old = prev.get(rid)
            if old is not None and new_ids:
                for (k, oid), t0 in old.items():
                    if k != "D" or ("D", oid) not in plan or oid in new_ids:
                        continue
                    o = sim.orders[oid]
                    tgt = o.deadline - c.safety
                    if t0 <= tgt + 1e-9 and plan[("D", oid)] > tgt + 1e-9:
                        replan = pre[(now, rid)][3][("D", oid)]
                        assert replan > tgt + 1e-9, (sim.label, now, rid, oid)
            prev[rid] = plan
        assert len(sim.log) > 0
        assert all(len(set(e[2])) == len(e[2]) for e in sim.log), "duplicate ids in a log entry"


# ====================================================================== 5. determinism
def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        va, vb = a[k], b[k]
        assert (va == vb) or (isinstance(va, float) and math.isnan(va) and math.isnan(vb)), k


def test_same_seed_same_metrics():
    cfg = CONFIGS["stress"].with_(hours=2.5)
    r1, r2 = run_day(cfg, 7), run_day(cfg, 7)
    for name in r1:
        _same(r1[name], r2[name])
    r3 = run_day(cfg, 8)
    assert any(r1[n] != r3[n] for n in r1)


def test_every_rule_sees_identical_orders_and_starts():
    cfg = CONFIGS["normal"]
    sims = make_sims(cfg, 3)
    ref = sims[0]
    fields = ("id", "t", "px", "py", "dx", "dy", "ready", "deadline", "pa", "da", "noise_p", "noise_d")
    for s in sims[1:]:
        assert len(s.orders) == len(ref.orders)
        for a, b in zip(ref.orders, s.orders):
            assert a is not b
            assert all(getattr(a, f) == getattr(b, f) for f in fields)
        assert [r.pos for r in s.riders] == [r.pos for r in ref.riders]
    assert [o.id for o in gen_orders(cfg, 3)] == [o.id for o in ref.orders]
    # orders do not depend on the fleet size or router either
    o2 = gen_orders(cfg.with_(riders=3), 3)
    assert [(o.t, o.px, o.noise_d) for o in o2] == [(o.t, o.px, o.noise_d) for o in ref.orders]


def test_order_ids_and_times_well_formed():
    c = CONFIGS["peak"]
    orders = gen_orders(c, 0)
    assert [o.id for o in orders] == list(range(len(orders)))
    ts = [o.t for o in orders]
    assert ts == sorted(ts) and ts[0] >= 0 and ts[-1] < c.hours * 60
    for o in orders:
        assert c.prep_lo <= o.ready - o.t <= c.prep_hi
        assert o.deadline == o.t + c.sla
        assert c.noise_lo <= o.noise_p <= c.noise_hi and c.noise_lo <= o.noise_d <= c.noise_hi
        assert math.hypot(o.px - o.dx, o.py - o.dy) >= 0.6 - 1e-9


# ====================================================================== 6. demand
N_DEMAND = 150


def _counts(cfg, window=None):
    out = []
    for s in range(N_DEMAND):
        ts = [o.t for o in gen_orders(cfg, 1000 + s)]
        out.append(len(ts) if window is None else sum(window[0] <= t < window[1] for t in ts))
    return np.array(out, float)


def _expected(cfg, a=0.0, b=None):
    b = cfg.hours * 60 if b is None else b
    pf = _profile_fn(cfg)
    g = np.linspace(a, b, 4001)
    return float(np.trapezoid([demand_rate(cfg, t, pf) for t in g], g))


def _close(counts, expect):
    se = math.sqrt(expect / len(counts))       # Poisson
    assert abs(counts.mean() - expect) < 4 * se + 0.01 * expect, (counts.mean(), expect, se)


def test_demand_mean_matches_rate():
    cfg = Cfg(router="straight", rate=24, hours=10)
    c = _counts(cfg)
    _close(c, cfg.rate * cfg.hours)
    assert abs(_expected(cfg) - cfg.rate * cfg.hours) < 0.01 * cfg.rate * cfg.hours
    assert 0.6 < c.var() / c.mean() < 1.5           # roughly Poisson


def test_demand_rain_multiplier():
    cfg = Cfg(router="straight", rate=24, hours=10, rain=True)
    _close(_counts(cfg), cfg.rate * cfg.hours * cfg.rain_demand)


def test_demand_spike_window():
    base = Cfg(router="straight", rate=24, hours=4)
    sp = base.with_(events=(SpikeEvent(120, 180, 2.0),))
    w = (120, 180)
    e0, e1 = _expected(base, *w), _expected(sp, *w)
    assert abs(e1 - 2 * e0) < 1e-6 * e0 + 0.05
    _close(_counts(sp, w), e1)
    _close(_counts(sp, (0, 120)), _expected(base, 0, 120))       # unchanged outside


def test_demand_time_of_day_profile():
    cfg = Cfg(router="straight", rate=24, hours=10)
    hrs = np.zeros(10)
    for s in range(60):
        for o in gen_orders(cfg, 2000 + s):
            hrs[int(o.t // 60)] += 1
    hrs /= 60
    ten, lunch, evening = hrs[0], hrs[2:4].mean(), hrs[7:9].mean()
    assert lunch > 1.4 * ten and evening > 1.6 * ten, hrs
    assert abs(hrs.sum() - 240) < 10


# ====================================================================== 7. metrics
def test_metrics_undelivered_count_as_late_and_cost():
    cfg = Cfg(router="straight", riders=2, rate=40, hours=2, drain=30)
    for name, m in run_day(cfg, 0).items():
        assert m["undelivered"] > 0, name
    for s in make_sims(cfg, 0):
        m = s.run()
        n = len(s.orders)
        ok = sum(1 for o in s.orders if o.delivered is not None and o.delivered - o.t <= cfg.sla + 1e-9)
        assert m["on_time"] == pytest.approx(100.0 * ok / n)
        delivered = n - m["undelivered"]
        assert m["on_time"] <= 100.0 * delivered / n + 1e-9


def test_metrics_cost_per_order(runs):
    for ch in runs:
        s = ch.sim
        m = s.metrics()
        c = s.cfg
        end = s.shift_end()
        paid_h = sum(min(r.online_min, end) for r in s.riders) / 60.0
        assert m["rider_cost_per_order"] == pytest.approx(paid_h * c.rider_cost_h / max(1, m["orders"] - m["undelivered"]))
        assert m["margin_per_order"] == pytest.approx(c.price - m["rider_cost_per_order"])
        if not c.events:
            # everybody on shift until the last delivery (within one step)
            assert paid_h == pytest.approx(c.riders * end / 60.0, abs=c.riders * c.dt / 60 + 1e-9)
        else:
            assert paid_h < c.riders * end / 60.0
        assert 0 <= m["util"] <= 100 and 0 <= m["on_time"] <= 100 and 0 <= m["batched"] <= 100
        if s.label in ("Nearest rider", "Staging at hubs"):
            assert m["batched"] == 0


def test_live_stats_consistent_with_metrics(runs):
    for ch in runs:
        s = ch.sim
        ls, m = s.live_stats(), s.metrics()
        assert ls["delivered"] == m["orders"] - m["undelivered"]
        assert ls["waiting"] == 0
        if m["undelivered"] == 0:
            assert ls["on_time"] == pytest.approx(m["on_time"])
            assert ls["avg_min"] == pytest.approx(m["avg_min"])


def test_rules_differ_and_batching_batches():
    ms = {}
    for seed in (0, 1):
        for ch in checked_runs("peak", seed):
            ms.setdefault(ch.sim.label, []).append(ch.sim.metrics())
    assert {r.name for r in RULES} == set(ms)
    assert np.mean([m["batched"] for m in ms["Batching"]]) > 10
    assert np.mean([m["batched"] for m in ms["Hold & combine"]]) > 0


# ====================================================================== OSM (optional)
def _osm_ready():
    try:
        from dispatch import routing_osm as ro
    except Exception:  # noqa: BLE001
        return False
    cfg = Cfg(router="osm")
    return os.path.exists(ro.NET_NPZ) and os.path.exists(ro.mat_path(cfg))


@pytest.mark.skipif(not _osm_ready(), reason="OSM router or its data/ cache not available")
def test_osm_router_invariants():
    from conftest import Checked
    cfg = scenario_cfg("normal", router="osm", hours=2.0)
    for s in make_sims(cfg, 0, track=True):
        ch = Checked(s)
        m = ch.run()
        assert not ch.violations, ch.violations[:3]
        assert m["undelivered"] == 0
        for o in s.orders:
            assert o.picked >= o.ready + cfg.pick_svc - EPS
            assert o.delivered >= o.picked + cfg.drop_svc - EPS
