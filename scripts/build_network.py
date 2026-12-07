"""
Build (or rebuild) the cached OpenStreetMap cycling network and travel-time matrices.

    .venv/bin/python scripts/build_network.py                 # build whatever is missing
    .venv/bin/python scripts/build_network.py --redownload    # fetch OSM again
    .venv/bin/python scripts/build_network.py --reprocess     # redo one-way/junction processing
    .venv/bin/python scripts/build_network.py --bike-kmh 16   # matrices for other speed params

Normal runs never need this: OSMRouter builds anything missing on first use.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dispatch.config import Cfg  # noqa: E402
from dispatch import routing_osm as ro  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redownload", action="store_true", help="delete the cached graph and download again")
    ap.add_argument("--reprocess", action="store_true", help="rebuild osm_net.npz and the matrices")
    ap.add_argument("--bike-kmh", type=float, default=None)
    ap.add_argument("--junction-s", type=float, default=None)
    ap.add_argument("--signal-s", type=float, default=None)
    a = ap.parse_args()
    cfg = Cfg()
    over = {k: v for k, v in dict(bike_kmh=a.bike_kmh, junction_s=a.junction_s,
                                  signal_s=a.signal_s).items() if v is not None}
    cfg = cfg.with_(**over)
    if a.redownload and os.path.exists(ro.RAW_GRAPHML):
        os.remove(ro.RAW_GRAPHML)
    if a.redownload or a.reprocess:
        for f in [ro.NET_NPZ, ro.mat_path(cfg)]:
            if os.path.exists(f):
                os.remove(f)
    t0 = time.time()
    r = ro.OSMRouter(cfg, verbose=True)
    print(f"done in {time.time() - t0:.1f} s: {r.describe()}")
    for f in sorted(os.listdir(ro.DATA_DIR)):
        p = os.path.join(ro.DATA_DIR, f)
        if os.path.isfile(p):
            print(f"  data/{f}: {os.path.getsize(p) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
