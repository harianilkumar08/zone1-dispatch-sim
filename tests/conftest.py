import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dispatch import Cfg, OfflineEvent, RainEvent, SpikeEvent, make_sims, scenario_cfg  # noqa: E402
from dispatch.engine import OFFLINE  # noqa: E402

EPS = 1e-6
HOURS = 5.0          # shortened day (10:00-15:00: quiet start + lunch peak) to keep the suite fast
SEEDS = (0, 1)

CONFIGS = {
    "normal": scenario_cfg("normal", router="straight", hours=HOURS),
    "peak": scenario_cfg("peak", router="straight", hours=HOURS),
    "rain": scenario_cfg("rain", router="straight", hours=HOURS),
    "stress": scenario_cfg("normal", router="straight", hours=HOURS, riders=20, events=(
        RainEvent(60, 120), SpikeEvent(150, 210, 2.0),
        OfflineEvent(90, 2, 15.0), OfflineEvent(200, 1, 5.0))),
}


class Checked:
    """A Sim run step by step with per-step invariant checks and a record of
    each rider's re-planned route just before every assignment."""

    def __init__(self, sim):
        self.sim = sim
        self.start = {r.id: r.pos for r in sim.riders}
        self.violations = []          # (time, message)
        self.pre = []                 # (now, rider_id, old route, old plan, new route, new plan)
        orig = sim.assign

        def assign(r, route, now, plan=None):
            old_route = list(r.route)
            old_plan = sim.eta(r, old_route, now) if old_route else {}
            orig(r, route, now, plan)
            self.pre.append((now, r.id, old_route, old_plan, list(r.route), sim.log[-1][3]))
        sim.assign = assign

    def check_routes(self):
        sim, c = self.sim, self.sim.cfg
        owner = {}
        for r in sim.riders:
            seen = {}
            for k, o in r.route:
                if (k, o.id) in seen:
                    self.violations.append((sim.now, f"order {o.id} stop {k} twice on rider {r.id}"))
                seen[(k, o.id)] = True
                if owner.setdefault(o.id, r.id) != r.id:
                    self.violations.append((sim.now, f"order {o.id} on riders {owner[o.id]} and {r.id}"))
                if o.rider != r.id:
                    self.violations.append((sim.now, f"order {o.id} on rider {r.id} but o.rider={o.rider}"))
                if k == "P" and o.picked is not None:
                    self.violations.append((sim.now, f"order {o.id} picked but P still on route"))
                if k == "D" and ("P", o.id) not in seen and o.picked is None:
                    self.violations.append((sim.now, f"order {o.id} D without P and not picked"))
                if k == "D" and o.delivered is not None:
                    self.violations.append((sim.now, f"order {o.id} delivered but D still on route"))
            if r.n_orders > c.max_batch:
                self.violations.append((sim.now, f"rider {r.id} has {r.n_orders} orders"))
            if r.stage == OFFLINE and r.route:
                self.violations.append((sim.now, f"offline rider {r.id} still has a route"))

    def run(self):
        sim = self.sim
        limit = sim.T + sim.cfg.drain
        while not sim.done() and sim.now < limit:
            sim.step()
            self.check_routes()
        return sim.metrics()


_CACHE = {}


def checked_runs(name, seed):
    """Run every rule once on (config, seed) with tracking; cached for the session."""
    key = (name, seed)
    if key not in _CACHE:
        runs = [Checked(s) for s in make_sims(CONFIGS[name], seed, track=True)]
        for ch in runs:
            ch.run()
        _CACHE[key] = runs
    return _CACHE[key]


@pytest.fixture(params=[(n, s) for n in CONFIGS for s in SEEDS], ids=lambda p: f"{p[0]}-seed{p[1]}")
def runs(request):
    return checked_runs(*request.param)
