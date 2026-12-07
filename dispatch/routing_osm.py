"""
Real-street routing on the OpenStreetMap cycling network of Zone 1.

Pipeline (each stage is cached under data/, so normal runs never touch the network):

  1. download   osmnx bike network for BOX (+ BBOX_PAD_KM), unsimplified, with the
                cycling tags we need          -> data/osm_bike_zone1.graphml
  2. process    one-way rules incl. legal cycle contraflow, largest strongly
                connected component, junction / signal clusters, compact arrays,
                simplified main-street background -> data/osm_net.npz
  3. matrices   anchor nodes on an ANCHOR_M grid, Dijkstra from every anchor:
                minutes and km of the time-optimal path anchor -> anchor
                                              -> data/osm_mat_<speed-key>.npz

Travel time model (all nominal: no rain, no traffic noise; the engine applies those)

  edge minutes = length / (bike_kmh * HW_FACTOR[highway])
               + penalty when the edge enters a junction cluster:
                   signalised junction            junction_s + signal_s
                   unsignalised, riding a main road past side streets
                                                  junction_s * PRIORITY_JUNCTION_FACTOR
                   unsignalised, minor street meeting a main road (give way)
                                                  junction_s
                   unsignalised, minor streets only
                                                  junction_s * MINOR_JUNCTION_FACTOR
                   stand-alone signal (mid-block pelican / toucan crossing)
                                                  signal_s * CROSSING_SIGNAL_FACTOR

  A junction is a node where >= 3 distinct non-minor streets meet. Junction nodes are
  grouped greedily around centres (JUNCTION_MERGE_M; dual carriageways, separately
  mapped cycle tracks and multi-node junctions become one junction) and every node
  within that radius belongs to it, so a route pays once per junction it passes.
  Signal nodes within SIGNAL_MERGE_M of a centre make it signalised.

  Path km in the matrices is the km of the time-optimal path (summed along the
  Dijkstra tree), not the length-shortest path.

  tt(a, b) = access(a) + M[anchor(a), anchor(b)] + access(b)
  access(p) = crow distance p -> its anchor node * ACCESS_DETOUR at cruise speed
  same anchor: crow(a, b) * SHORT_DETOUR at cruise speed.
"""
import hashlib
import math
import os
import time

import numpy as np

from .config import BOX, KM_LAT, KM_LON, ORIGIN
from .routing import Router, latlon, xy

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_GRAPHML = os.path.join(DATA_DIR, "osm_bike_zone1.graphml")
NET_NPZ = os.path.join(DATA_DIR, "osm_net.npz")
NET_VERSION = 5                      # bump when the processing below changes

# ---------------------------------------------------------------- download
BBOX_PAD_KM = 0.6                    # download this much beyond BOX so edge trips route sensibly
OVERPASS_URLS = [                    # tried in order (osmnx wants the base URL, no /interpreter)
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass.private.coffee/api",
]
USER_AGENT = "zone1-dispatch-simulator/1.0 (osmnx; research simulation)"
EXTRA_WAY_TAGS = ["oneway:bicycle", "cycleway", "cycleway:left", "cycleway:right", "cycleway:both",
                  "cycleway:left:oneway", "cycleway:right:oneway", "cycleway:both:oneway",
                  "bicycle", "bicycle:backward", "segregated"]
EXTRA_NODE_TAGS = ["crossing", "traffic_signals"]

# ---------------------------------------------------------------- speed model
# Speed multiplier on Cfg.bike_kmh by OSM highway class (`*_link` uses its parent class).
HW_FACTOR = {
    "cycleway": 1.10,        # segregated tracks / Cycleways (CS3, CS6...): few conflicts
    "trunk": 0.90,           # red routes, gyratories: buses, pinch points, heavy traffic
    "primary": 0.90,         # busy A roads
    "secondary": 0.95,
    "tertiary": 1.00,
    "unclassified": 1.00,
    "residential": 1.00,
    "busway": 1.00,
    "road": 0.90,
    "living_street": 0.75,   # shared surface, pedestrians
    "service": 0.80,         # mews, yards, car-park lanes
    "path": 0.85,            # park paths open to bikes
    "bridleway": 0.70,
    "track": 0.70,
    "footway": 0.60,         # only included where bicycle=yes|designated (shared paths)
    "pedestrian": 0.50,      # pedestrianised streets: crowds, often walk the bike
}
DEFAULT_HW_FACTOR = 0.90
DISMOUNT_FACTOR = 0.30       # bicycle=dismount: walking the bike (~4.5 km/h at 15 km/h cruise)
MINOR_HW = {"service", "track", "path", "footway", "bridleway"}   # don't make junctions
MAJOR_HW = {"trunk", "primary", "secondary", "tertiary"}          # "main-road" junctions
JUNCTION_MERGE_M = 30.0      # junction nodes within this of a junction centre are the same junction
SIGNAL_MERGE_M = 35.0        # a signal node this close to a junction centre signalises it
# Share of junction_s charged when entering an UNSIGNALISED junction (signalised: full
# junction_s + signal_s, whatever road you are on):
PRIORITY_JUNCTION_FACTOR = 0.25  # riding along a main road past side streets (you have priority)
MINOR_JUNCTION_FACTOR = 0.5      # minor street meeting only minor streets
#                                  (minor street / cycleway meeting a main road: 1.0, give way)
CROSSING_SIGNAL_FACTOR = 0.5 # stand-alone signalised crossing: ~half the time you hit red
ACCESS_DETOUR = 0.7          # door <-> anchor node leg: crow km x this at cruise speed (fitted: zero
#                              mean bias vs exact full-graph door-to-door routing on 300 orders)
SHORT_DETOUR = 1.30          # same-anchor hops: crow km x this at cruise speed

# ---------------------------------------------------------------- anchors
ANCHOR_M = 150.0             # anchor grid spacing (m)
ANCHOR_MARGIN_KM = 0.15      # anchor grid extends this far beyond BOX
ANCHOR_MAX_SNAP_M = 100.0    # grid points further than this from any road get no anchor
ANCHOR_SEARCH_M = 75.0       # look this far from a grid point for a well-connected node
ANCHOR_BAD_M = 60.0          # score handicap for nodes not on an ordinary two-way street
ANCHOR_GOOD_HW = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                  "cycleway"}
CHUNK = 64                   # Dijkstra sources per batch (memory: CHUNK x nodes x 12 bytes)

CONTRAFLOW_VALUES = {"opposite", "opposite_lane", "opposite_track", "opposite_share_busway"}
SIDE_LANE_VALUES = {"lane", "track", "share_busway", "shared_lane"}


def _log(verbose, msg):
    if verbose:
        print(f"[routing_osm] {msg}", flush=True)


# ====================================================================== 1. download
_DOWNLOAD_ERROR = None


def download_graph(verbose=True):
    """Fetch the bike network with osmnx, trying several Overpass servers. Returns the graph."""
    import osmnx as ox

    ox.settings.http_user_agent = USER_AGENT
    ox.settings.log_console = False
    ox.settings.use_cache = True
    ox.settings.cache_folder = os.path.join(DATA_DIR, "_overpass_cache")
    ox.settings.requests_timeout = 180
    for t in EXTRA_WAY_TAGS:
        if t not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + [t]
    for t in EXTRA_NODE_TAGS:
        if t not in ox.settings.useful_tags_node:
            ox.settings.useful_tags_node = list(ox.settings.useful_tags_node) + [t]

    lat0, lon0 = latlon(-BBOX_PAD_KM, -BBOX_PAD_KM)
    lat1, lon1 = latlon(BOX[0] + BBOX_PAD_KM, BOX[1] + BBOX_PAD_KM)
    bbox = (lon0, lat0, lon1, lat1)                   # osmnx 2: (left, bottom, right, top)
    access = ox.settings.default_access
    filters = [
        # osmnx's own "bike" filter...
        f'["highway"]["area"!~"yes"]{access}'
        f'["highway"!~"abandoned|bus_guideway|construction|corridor|elevator|'
        f'escalator|footway|motor|no|planned|platform|proposed|raceway|razed|'
        f'rest_area|services|steps"]["bicycle"!~"no"]["service"!~"private"]',
        # ...plus shared foot/cycle paths, which it drops
        f'["highway"="footway"]["area"!~"yes"]{access}["bicycle"~"^(yes|designated|permissive)$"]',
    ]
    global _DOWNLOAD_ERROR
    if _DOWNLOAD_ERROR:                  # don't retry every server again in the same process
        raise RuntimeError(_DOWNLOAD_ERROR)
    errors = []
    for url in OVERPASS_URLS:
        ox.settings.overpass_url = url
        # one single query per build, so skip the /status pre-check (it stalls on dead servers)
        ox.settings.overpass_rate_limit = False
        _log(verbose, f"downloading bike network from {url} ...")
        t0 = time.time()
        try:
            G = ox.graph_from_bbox(bbox, simplify=False, retain_all=True,
                                   truncate_by_edge=True, custom_filter=filters)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {type(e).__name__}: {str(e)[:120]}")
            _log(verbose, f"  failed ({errors[-1]})")
            continue
        _log(verbose, f"  ok: {len(G)} nodes, {G.number_of_edges()} edges in {time.time() - t0:.0f} s")
        return G
    _DOWNLOAD_ERROR = ("no cached network in data/ and could not download the OSM bike network "
                       "from any Overpass server: " + " | ".join(errors))
    raise RuntimeError(_DOWNLOAD_ERROR)


def load_or_download_graph(verbose=True):
    import osmnx as ox
    if os.path.exists(RAW_GRAPHML):
        _log(verbose, f"loading {os.path.basename(RAW_GRAPHML)}")
        return ox.load_graphml(RAW_GRAPHML)
    G = download_graph(verbose)
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = RAW_GRAPHML + ".tmp"
    ox.save_graphml(G, tmp)
    os.replace(tmp, RAW_GRAPHML)
    _log(verbose, f"saved {RAW_GRAPHML} ({os.path.getsize(RAW_GRAPHML) / 1e6:.1f} MB)")
    return G


# ====================================================================== 2. process
def _s(v):
    """Tag value as a lower-case string ('' if missing)."""
    if v is None:
        return ""
    if isinstance(v, list):
        v = v[0]
    return str(v).strip().lower()


def _contraflow_ok(d):
    """True if a one-way way may legally be cycled against the flow."""
    if _s(d.get("junction")) in ("roundabout", "circular"):
        return False
    if _s(d.get("oneway:bicycle")) in ("no", "false", "0"):
        return True
    if _s(d.get("bicycle:backward")) in ("yes", "designated", "permissive"):
        return True
    if _s(d.get("cycleway")) in CONTRAFLOW_VALUES:
        return True
    for side in ("left", "right", "both"):
        v = _s(d.get(f"cycleway:{side}"))
        if v in CONTRAFLOW_VALUES:
            return True
        if v in SIDE_LANE_VALUES and _s(d.get(f"cycleway:{side}:oneway")) in ("-1", "no"):
            return True
    return False


def _hw(d):
    h = _s(d.get("highway"))
    return h[:-5] if h.endswith("_link") else h


def _hw_factor(d):
    if _s(d.get("bicycle")) == "dismount":
        return DISMOUNT_FACTOR
    return HW_FACTOR.get(_hw(d), DEFAULT_HW_FACTOR)


def process_graph(G, verbose=True):
    """Graph -> compact arrays (saved to NET_NPZ). Returns the dict of arrays."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    t0 = time.time()
    # ---- directed edge list with one-way / contraflow rules
    edges = {}                              # (u, v) -> (length_m, factor, highway, contraflow)
    n_contra = n_bike_oneway = 0
    oneway_ways = {}                        # (u, v) of one-way edges -> attrs
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        L = float(d.get("length", 0.0))
        # bikes-only one-way on a two-way street: drop the reverse direction
        if _s(d.get("oneway:bicycle")) in ("yes", "true", "1") and d.get("reversed") in (True, "True"):
            n_bike_oneway += 1
            continue
        rec = (L, _hw_factor(d), _hw(d), False)
        if (u, v) not in edges or edges[(u, v)][0] / edges[(u, v)][1] > L / rec[1]:
            edges[(u, v)] = rec
        if d.get("oneway") in (True, "True") and _contraflow_ok(d):
            oneway_ways[(u, v)] = rec
    for (u, v), rec in oneway_ways.items():
        if (v, u) not in edges:
            edges[(v, u)] = (rec[0], rec[1], rec[2], True)
            n_contra += 1
    _log(verbose, f"contraflow: added {n_contra} reverse edges on legal cycle-contraflow one-ways; "
                  f"{n_bike_oneway} bike-only one-way reverse edges removed")

    # ---- largest strongly connected component
    ids = np.array(list(G.nodes), dtype=np.int64)
    idx = {n: i for i, n in enumerate(ids)}
    U = np.array([idx[u] for u, v in edges], np.int64)
    V = np.array([idx[v] for u, v in edges], np.int64)
    N = len(ids)
    A = coo_matrix((np.ones(len(U)), (U, V)), shape=(N, N)).tocsr()
    ncomp, lab = connected_components(A, directed=True, connection="strong")
    big = np.bincount(lab).argmax()
    keep = lab == big
    new = -np.ones(N, np.int64)
    new[keep] = np.arange(keep.sum())
    ek = keep[U] & keep[V]
    recs = list(edges.values())
    eu, ev = new[U[ek]], new[V[ek]]
    elen = np.array([r[0] for r in recs], float)[ek] / 1000.0          # km
    efac = np.array([r[1] for r in recs], float)[ek]
    ehw = np.array([r[2] for r in recs], object)[ek]
    econ = np.array([r[3] for r in recs], bool)[ek]
    ids = ids[keep]
    lat = np.array([G.nodes[n]["y"] for n in ids])
    lon = np.array([G.nodes[n]["x"] for n in ids])
    nx_, ny_ = (lon - ORIGIN[1]) * KM_LON, (lat - ORIGIN[0]) * KM_LAT
    n = len(ids)
    _log(verbose, f"largest strongly connected component: {n} of {N} nodes, {len(eu)} directed edges")

    # ---- node flags: junction (>= 3 distinct non-minor neighbours), signal, road rank
    major = np.array([h not in MINOR_HW for h in ehw])
    a, b = eu[major], ev[major]
    pair = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
    deg = np.bincount(pair.ravel(), minlength=n)
    is_junc = deg >= 3
    is_sig = np.array([_s(G.nodes[i].get("highway")) == "traffic_signals" for i in ids])
    erank = np.array([2 if h in MAJOR_HW else 0 for h in ehw], np.int8)
    rank = np.zeros(n, np.int8)
    np.maximum.at(rank, eu, erank)
    np.maximum.at(rank, ev, erank)

    # ---- background: main streets + cycleways, merged and simplified
    bg = _background(nx_, ny_, eu, ev, ehw)
    _log(verbose, f"background: {len(bg)} segments")

    net = dict(version=np.int64(NET_VERSION), osmid=ids, x=nx_, y=ny_,
               eu=eu.astype(np.int32), ev=ev.astype(np.int32), elen=elen, efac=efac,
               econ=econ, ehw=np.array([str(h) for h in ehw]),
               is_junc=is_junc, is_sig=is_sig, rank=rank, deg=deg.astype(np.int16), bg=bg,
               n_contra=np.int64(econ.sum()), n_raw_nodes=np.int64(len(G)),
               n_raw_edges=np.int64(G.number_of_edges()))
    net.update(make_clusters(net, verbose))
    _log(verbose, f"processed in {time.time() - t0:.1f} s")
    return net


def make_clusters(net, verbose=False):
    """Group junction / signal nodes into physical junctions (bounded size, no chaining).

    Greedy centre-based clustering: take the most important unassigned node (signalised,
    then major-road, then highest degree) as a centre; every unassigned junction node within
    JUNCTION_MERGE_M and signal node within SIGNAL_MERGE_M joins it. Cluster diameter is thus
    at most 2 x radius, so long dense streets do not chain into one giant junction.
    """
    from scipy.spatial import cKDTree
    x, y = net["x"], net["y"]
    is_junc, is_sig, rank, deg = net["is_junc"], net["is_sig"], net["rank"], net["deg"]
    n = len(x)
    key = np.flatnonzero(is_junc | is_sig)
    pts = np.stack([x[key], y[key]], 1)
    tree = cKDTree(pts)
    prio = (is_sig[key] & is_junc[key]) * 1000 + is_junc[key] * 100 + rank[key] * 10 + np.minimum(deg[key], 9)
    order = np.argsort(-prio, kind="stable")
    cl_key = -np.ones(len(key), np.int64)
    r = max(JUNCTION_MERGE_M, SIGNAL_MERGE_M) / 1000.0
    nc = 0
    jk, sk = is_junc[key], is_sig[key]
    centres = []
    for i in order:
        if cl_key[i] >= 0:
            continue
        cl_key[i] = nc
        centres.append(i)
        for j in tree.query_ball_point(pts[i], r):
            if cl_key[j] >= 0:
                continue
            dm = math.hypot(pts[j, 0] - pts[i, 0], pts[j, 1] - pts[i, 1]) * 1000
            if (jk[j] and dm <= JUNCTION_MERGE_M) or (sk[j] and not jk[j] and dm <= SIGNAL_MERGE_M):
                cl_key[j] = nc
        nc += 1
    # every node (incl. shape nodes) near a centre belongs to it, so a route crossing a
    # junction area enters its cluster exactly once
    cluster = -np.ones(n, np.int32)
    d, c = cKDTree(pts[centres]).query(np.stack([x, y], 1), distance_upper_bound=JUNCTION_MERGE_M / 1000.0)
    near = np.isfinite(d)
    cluster[near] = c[near]
    cluster[key] = cl_key
    cl_junc = np.zeros(nc, bool)
    cl_sig = np.zeros(nc, bool)
    cl_major = np.zeros(nc, bool)
    np.logical_or.at(cl_junc, cl_key, jk)
    np.logical_or.at(cl_sig, cl_key, sk)
    np.logical_or.at(cl_major, cl_key, rank[key] >= 2)
    _log(verbose, f"{is_junc.sum()} junction nodes -> {cl_junc.sum()} junctions "
                  f"({(cl_junc & cl_major).sum()} on main roads, {(cl_junc & cl_sig).sum()} signalised); "
                  f"{(~cl_junc & cl_sig).sum()} stand-alone signal crossings ({is_sig.sum()} signal nodes)")
    return dict(cluster=cluster, cl_junc=cl_junc, cl_sig=cl_sig, cl_major=cl_major)


def _background(x, y, eu, ev, ehw, tol_km=0.006):
    from shapely.geometry import MultiLineString
    from shapely.ops import linemerge
    main = {"trunk", "primary", "secondary", "tertiary", "cycleway"}
    sel = np.array([h in main for h in ehw])
    a, b = eu[sel], ev[sel]
    pairs = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
    lines = [((x[i], y[i]), (x[j], y[j])) for i, j in pairs]
    if not lines:
        return np.zeros((0, 4))
    merged = linemerge(MultiLineString(lines))
    geoms = getattr(merged, "geoms", [merged])
    segs = []
    for g in geoms:
        c = np.asarray(g.simplify(tol_km).coords)
        segs.extend(np.hstack([c[:-1], c[1:]]))
    return np.array(segs, float)


def load_or_build_net(verbose=True):
    if os.path.exists(NET_NPZ):
        z = np.load(NET_NPZ, allow_pickle=False)
        if int(z["version"]) == NET_VERSION:
            return {k: z[k] for k in z.files}
        _log(verbose, "osm_net.npz is from an older version, rebuilding")
    G = load_or_download_graph(verbose)
    net = process_graph(G, verbose)
    _atomic_savez(NET_NPZ, net)
    return net


def _atomic_savez(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


# ====================================================================== 3. matrices
def edge_minutes(net, bike_kmh, junction_s, signal_s):
    """Per directed edge: riding minutes incl. the junction / signal penalty for entering v."""
    ride = net["elen"] / (bike_kmh * net["efac"]) * 60.0
    cl = net["cluster"]
    cu, cv = cl[net["eu"]], cl[net["ev"]]
    enter = (cv >= 0) & (cv != cu)
    cvj = np.where(cv >= 0, cv, 0)
    junc, sig, major = net["cl_junc"][cvj], net["cl_sig"][cvj], net["cl_major"][cvj]
    on_major = np.isin(net["ehw"], list(MAJOR_HW))
    jpen = junction_s * np.where(sig, 1.0,
                                 np.where(on_major, PRIORITY_JUNCTION_FACTOR,
                                          np.where(major, 1.0, MINOR_JUNCTION_FACTOR)))
    pen_s = np.where(junc, jpen + np.where(sig, signal_s, 0.0),
                     np.where(sig, signal_s * CROSSING_SIGNAL_FACTOR, 0.0))
    return ride + np.where(enter, pen_s, 0.0) / 60.0


def _csr(net, w):
    from scipy.sparse import csr_matrix
    n = len(net["x"])
    return csr_matrix((np.maximum(w, 1e-9), (net["eu"], net["ev"])), shape=(n, n))


def choose_anchors(net):
    """One road node per ANCHOR_M grid point: the best-connected node near it.

    Candidates within ANCHOR_SEARCH_M of the grid point are scored by distance plus
    ANCHOR_BAD_M if the node sits on a slow / dead-end class (pedestrian, service, path...)
    or can only be ridden through one way, so anchors sit on ordinary two-way streets
    where possible (a badly placed anchor biases every trip that snaps to it).
    """
    from scipy.spatial import cKDTree
    x, y, eu, ev = net["x"], net["y"], net["eu"], net["ev"]
    n = len(x)
    good_e = np.isin(net["ehw"], list(ANCHOR_GOOD_HW))
    good_node = np.zeros(n, bool)
    good_node[eu[good_e]] = True
    good_node[ev[good_e]] = True
    # two-way: some neighbour reachable both ways
    k1 = eu.astype(np.int64) * n + ev
    k2 = ev.astype(np.int64) * n + eu
    both = np.isin(k1, k2)
    twoway = np.zeros(n, bool)
    twoway[eu[both]] = True
    outdeg = np.bincount(eu, minlength=n)
    ok = good_node & twoway & (outdeg >= 2)
    score_pen = np.where(ok, 0.0, ANCHOR_BAD_M / 1000.0)

    s = ANCHOR_M / 1000.0
    gx = np.arange(-ANCHOR_MARGIN_KM, BOX[0] + ANCHOR_MARGIN_KM + 1e-9, s)
    gy = np.arange(-ANCHOR_MARGIN_KM, BOX[1] + ANCHOR_MARGIN_KM + 1e-9, s)
    P = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    tree = cKDTree(np.stack([x, y], 1))
    d, i = tree.query(P, k=32, distance_upper_bound=ANCHOR_SEARCH_M / 1000.0)
    valid = np.isfinite(d)
    ii = np.where(valid, i, 0)
    score = np.where(valid, d + score_pen[ii], np.inf)
    best = score.argmin(1)
    rows = np.arange(len(P))
    has = np.isfinite(score[rows, best]) & (d[:, 0] <= ANCHOR_MAX_SNAP_M / 1000.0)
    return np.unique(ii[rows, best][has]).astype(np.int64)


def matrix_key(cfg):
    s = (f"v{NET_VERSION}|{cfg.bike_kmh:g}|{cfg.junction_s:g}|{cfg.signal_s:g}|{ANCHOR_M:g}|"
         f"{ANCHOR_MARGIN_KM:g}|{ANCHOR_SEARCH_M:g}|{ANCHOR_BAD_M:g}|{sorted(HW_FACTOR.items())}|{DEFAULT_HW_FACTOR}|{DISMOUNT_FACTOR}|"
         f"{CROSSING_SIGNAL_FACTOR}|{MINOR_JUNCTION_FACTOR}|{PRIORITY_JUNCTION_FACTOR}|{JUNCTION_MERGE_M}|{SIGNAL_MERGE_M}")
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def mat_path(cfg):
    return os.path.join(DATA_DIR, f"osm_mat_{cfg.bike_kmh:g}kmh_{cfg.junction_s:g}j_"
                                  f"{cfg.signal_s:g}s_{matrix_key(cfg)}.npz")


def build_matrices(net, cfg, verbose=True):
    """Anchor x anchor minutes and km of the time-optimal path (scipy Dijkstra + tree sums)."""
    from scipy.sparse.csgraph import dijkstra
    t0 = time.time()
    w = edge_minutes(net, cfg.bike_kmh, cfg.junction_s, cfg.signal_s)
    G = _csr(net, w)
    n = G.shape[0]
    anchors = choose_anchors(net)
    na = len(anchors)
    _log(verbose, f"{na} anchors on a {ANCHOR_M:.0f} m grid; Dijkstra over {n} nodes ...")
    # parent-edge length lookup: key u * n + v -> km (edges are unique per (u, v))
    ekey = net["eu"].astype(np.int64) * n + net["ev"]
    order = np.argsort(ekey)
    ekey, elen = ekey[order], net["elen"][order]
    T = np.empty((na, na), np.float32)
    K = np.empty((na, na), np.float32)
    cols = np.arange(n)
    for s0 in range(0, na, CHUNK):
        src = anchors[s0:s0 + CHUNK]
        dist, pred = dijkstra(G, directed=True, indices=src, return_predecessors=True)
        T[s0:s0 + len(src)] = dist[:, anchors]
        root = pred < 0
        anc = np.where(root, cols[None, :], pred).astype(np.int64)
        k = anc * n + cols[None, :]
        pos = np.searchsorted(ekey, k)
        pos = np.minimum(pos, len(ekey) - 1)
        acc = np.where(root, 0.0, elen[pos])
        # pointer jumping: acc[r, v] = km from v up to anc[r, v]
        while True:
            nxt = np.take_along_axis(anc, anc, 1)
            if np.array_equal(nxt, anc):
                break
            acc = acc + np.take_along_axis(acc, anc, 1)
            anc = nxt
        K[s0:s0 + len(src)] = acc[:, anchors]
        _log(verbose, f"  {min(s0 + CHUNK, na)}/{na} sources, {time.time() - t0:.0f} s")
    if not np.isfinite(T).all():
        raise RuntimeError("anchor matrix has unreachable pairs")
    return dict(anchors=anchors, T=T, K=K, key=np.array(matrix_key(cfg)),
                build_s=np.float64(time.time() - t0))


def _load_mat(p, cfg):
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        if str(z["key"]) == matrix_key(cfg):
            return {k: z[k] for k in z.files}
    return None


def load_or_build_matrices(net, cfg, verbose=True):
    """Load the cached matrices for these speed params, or build them (~1.5 min).

    A lock file makes parallel workers (report mode) wait for one builder instead of
    all building the same matrices at once.
    """
    p = mat_path(cfg)
    m = _load_mat(p, cfg)
    if m is not None:
        return m
    lock = p + ".lock"
    import sys
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - os.path.getmtime(lock) > 900:       # stale lock (crashed builder)
                try:
                    os.remove(lock)
                except OSError:
                    pass
                continue
            time.sleep(1.0)
            m = _load_mat(p, cfg)
            if m is not None:
                return m
    try:
        m = _load_mat(p, cfg)                 # built while we waited for the lock?
        if m is not None:
            return m
        print(f"[routing_osm] building travel-time matrices for bike_kmh={cfg.bike_kmh:g}, "
              f"junction_s={cfg.junction_s:g}, signal_s={cfg.signal_s:g} (one-off, ~1-2 min)...",
              file=sys.stderr, flush=True)
        m = build_matrices(net, cfg, verbose)
        _atomic_savez(p, m)
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass
    keep = int(os.environ.get("OSM_KEEP_MATRICES", "6"))      # prune old speed-param caches
    old = sorted((f for f in os.listdir(DATA_DIR) if f.startswith("osm_mat_") and f.endswith(".npz")),
                 key=lambda f: os.path.getmtime(os.path.join(DATA_DIR, f)), reverse=True)
    for f in old[keep:]:
        try:
            os.remove(os.path.join(DATA_DIR, f))
        except OSError:
            pass
    _log(verbose, f"saved {os.path.basename(p)} ({os.path.getsize(p) / 1e6:.1f} MB)")
    return m


# ====================================================================== router
class OSMRouter(Router):
    name = "osm"

    def __init__(self, cfg, verbose=False):
        t0 = time.time()
        self.cfg = cfg
        self.net = load_or_build_net(verbose)
        m = load_or_build_matrices(self.net, cfg, verbose)
        self.anchors = m["anchors"]
        self.na = len(self.anchors)
        self._Tarr, self._Karr = m["T"], m["K"]
        self._T = memoryview(np.ascontiguousarray(m["T"]).ravel())      # index -> python float, fast
        self._K = memoryview(np.ascontiguousarray(m["K"]).ravel())
        self.kmh = cfg.bike_kmh
        self.v = cfg.bike_kmh / 60.0                                   # km per minute
        ax, ay = self.net["x"][self.anchors], self.net["y"][self.anchors]
        self._axy = np.stack([ax, ay], 1)
        from scipy.spatial import cKDTree
        self._atree = cKDTree(self._axy)
        self._ax, self._ay = ax.tolist(), ay.tolist()
        self._snap = {}
        self._paths = {}
        self._pred = {}
        self._G = None
        self._ntree = None
        self.load_s = time.time() - t0
        _log(verbose, f"ready in {self.load_s:.2f} s")

    # ---------------------------------------------------------------- snapping
    def _snap_point(self, p):
        x, y = float(p[0]), float(p[1])
        d, i = self._atree.query((x, y))
        i = int(i)
        acc_km = float(d) * ACCESS_DETOUR
        rec = (i, acc_km / self.v, acc_km, x, y)
        if len(self._snap) > 2_000_000:
            self._snap.clear()
        try:
            self._snap[p] = rec
        except TypeError:                     # unhashable (list) point
            pass
        return rec

    def _get(self, p):
        try:
            return self._snap[p]
        except (KeyError, TypeError):
            return self._snap_point(p if isinstance(p, tuple) else tuple(p))

    # ---------------------------------------------------------------- queries
    def tt(self, a, b):
        if a == b:
            return 0.0
        try:
            ia, ta = self._snap[a][:2]
        except (KeyError, TypeError):
            ia, ta = self._get(a)[:2]
        try:
            ib, tb = self._snap[b][:2]
        except (KeyError, TypeError):
            ib, tb = self._get(b)[:2]
        if ia == ib:
            return math.hypot(a[0] - b[0], a[1] - b[1]) * SHORT_DETOUR / self.v
        return ta + self._T[ia * self.na + ib] + tb

    def km(self, a, b):
        if a == b:
            return 0.0
        ra, rb = self._get(a), self._get(b)
        if ra[0] == rb[0]:
            return math.hypot(a[0] - b[0], a[1] - b[1]) * SHORT_DETOUR
        return ra[2] + self._K[ra[0] * self.na + rb[0]] + rb[2]

    # ---------------------------------------------------------------- full-graph paths
    def _graph(self):
        if self._G is None:
            w = edge_minutes(self.net, self.cfg.bike_kmh, self.cfg.junction_s, self.cfg.signal_s)
            self._G = _csr(self.net, w)
        return self._G

    def _pred_from(self, node):
        pr = self._pred.get(node)
        if pr is None:
            from scipy.sparse.csgraph import dijkstra
            _, pr = dijkstra(self._graph(), directed=True, indices=int(node), return_predecessors=True)
            if len(self._pred) > 256:
                self._pred.clear()
            self._pred[node] = pr
        return pr

    def path(self, a, b):
        a, b = tuple(a), tuple(b)
        ia, ib = self._get(a)[0], self._get(b)[0]
        if ia == ib:
            return [a, b]
        key = (ia, ib)
        mid = self._paths.get(key)
        if mid is None:
            src, dst = int(self.anchors[ia]), int(self.anchors[ib])
            pr = self._pred_from(src)
            nodes = [dst]
            while nodes[-1] != src and pr[nodes[-1]] >= 0:
                nodes.append(int(pr[nodes[-1]]))
            nodes.reverse()
            x, y = self.net["x"], self.net["y"]
            mid = [(float(x[k]), float(y[k])) for k in nodes]
            if len(self._paths) > 50_000:
                self._paths.clear()
            self._paths[key] = mid
        return [a] + mid + [b]

    def exact_tt_km(self, a, b):
        """Full-graph door-to-door minutes and km via the nearest road nodes (for calibration)."""
        from scipy.spatial import cKDTree
        if self._ntree is None:
            self._ntree = cKDTree(np.stack([self.net["x"], self.net["y"]], 1))
        (da, na_), (db, nb) = self._ntree.query(a), self._ntree.query(b)
        if na_ == nb:
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            return d * SHORT_DETOUR / self.v, d * SHORT_DETOUR
        pr = self._pred_from(int(na_))
        nodes = [int(nb)]
        while nodes[-1] != na_:
            nodes.append(int(pr[nodes[-1]]))
        nodes = np.array(nodes[::-1])
        w = edge_minutes(self.net, self.cfg.bike_kmh, self.cfg.junction_s, self.cfg.signal_s)
        n = len(self.net["x"])
        ekey = self.net["eu"].astype(np.int64) * n + self.net["ev"]
        lut = dict(zip(ekey.tolist(), range(len(ekey)))) if not hasattr(self, "_lut") else self._lut
        self._lut = lut
        e = [lut[int(u) * n + int(v)] for u, v in zip(nodes[:-1], nodes[1:])]
        t = float(w[e].sum()) + (da + db) / self.v
        k = float(self.net["elen"][e].sum()) + da + db
        return t, k

    # ---------------------------------------------------------------- drawing / info
    def background_segments(self):
        return [((s[0], s[1]), (s[2], s[3])) for s in self.net["bg"].tolist()]

    def describe(self):
        n, e = len(self.net["x"]), len(self.net["eu"])
        return (f"real OpenStreetMap cycling network: {n:,} nodes, {e:,} directed edges "
                f"({int(self.net['n_contra']):,} legal contraflow), {self.na:,} anchors @ {ANCHOR_M:.0f} m; "
                f"cruise {self.kmh:g} km/h (cycleway x{HW_FACTOR['cycleway']:g}, A-roads "
                f"x{HW_FACTOR['primary']:g}, pedestrian x{HW_FACTOR['pedestrian']:g}), "
                f"+{self.cfg.junction_s:g} s/junction, +{self.cfg.signal_s:g} s/signal")
