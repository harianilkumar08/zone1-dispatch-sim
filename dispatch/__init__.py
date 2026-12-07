"""Zone 1 one-hour delivery dispatch simulator."""
from .config import (AREAS, BOX, PROFILES, SCENARIOS, STRESS, THAMES, Cfg, OfflineEvent,
                     RainEvent, SpikeEvent, scenario_cfg)
from .engine import Sim
from .orders import Order, gen_orders
from .routing import get_router, latlon, xy
from .rules import RULES, DispatchRule, make_rules


def make_sims(cfg, seed, rules=None, router=None, orders=None, track=False):
    """One Sim per rule, all on the same orders and the same rider start positions."""
    router = router or get_router(cfg)
    orders = orders if orders is not None else gen_orders(cfg, seed)
    return [Sim(cfg, rule, orders, router, seed, track=track) for rule in make_rules(cfg, rules)]


def run_day(cfg, seed, rules=None, router=None):
    """Run every rule on one simulated day; returns {rule name: metrics dict}."""
    return {s.label: s.run() for s in make_sims(cfg, seed, rules, router)}
