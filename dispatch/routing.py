"""
Travel times.

A Router answers three questions about two points given in local km (x east, y north):
  tt(a, b)   nominal riding minutes at normal speed (no rain, no traffic noise)
  km(a, b)   road kilometres ridden
  path(a, b) list of (x, y) points along the street (for drawing only)

Two implementations:
  StraightRouter  straight line x detour factor at a fixed speed (always available)
  OSMRouter       real OpenStreetMap cycling network (dispatch/routing_osm.py)

get_router(cfg) picks one and says which in `router.name` / `router.describe()`.
"""
import math

from .config import KM_LAT, KM_LON, ORIGIN


def xy(lat, lon):
    return ((lon - ORIGIN[1]) * KM_LON, (lat - ORIGIN[0]) * KM_LAT)


def latlon(x, y):
    return (ORIGIN[0] + y / KM_LAT, ORIGIN[1] + x / KM_LON)


class Router:
    name = "base"

    def tt(self, a, b):
        raise NotImplementedError

    def km(self, a, b):
        raise NotImplementedError

    def path(self, a, b):
        return [tuple(a), tuple(b)]

    def describe(self):
        return self.name


class StraightRouter(Router):
    name = "straight-line"

    def __init__(self, cfg):
        self.detour = cfg.detour
        self.kmh = cfg.straight_kmh
        self.v = cfg.straight_kmh / 60.0          # road km per minute

    def km(self, a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1]) * self.detour

    def tt(self, a, b):
        return self.km(a, b) / self.v

    def describe(self):
        return (f"straight-line fallback: crow-flies distance x {self.detour:.2f} detour "
                f"at {self.kmh:.0f} km/h")


_CACHE = {}


def get_router(cfg, verbose=False):
    """Return a router for cfg.router ('osm', 'straight' or 'auto'). Cached per settings."""
    want = cfg.router
    key = (want, cfg.bike_kmh, cfg.junction_s, cfg.signal_s, cfg.straight_kmh, cfg.detour)
    if key in _CACHE:
        return _CACHE[key]
    router, why = None, ""
    if want in ("osm", "auto"):
        try:
            from .routing_osm import OSMRouter
            router = OSMRouter(cfg, verbose=verbose)
        except Exception as e:  # noqa: BLE001 - any failure means fall back
            if want == "osm":
                raise
            why = f"OpenStreetMap routing unavailable ({type(e).__name__}: {e}); "
    if router is None:
        router = StraightRouter(cfg)
    router.fallback_reason = why
    _CACHE[key] = router
    if verbose:
        print(f"[routing] {why}using {router.describe()}")
    return router
