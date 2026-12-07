#!/usr/bin/env python3
"""
Zone 1 one-hour delivery: dispatch simulator
============================================

  python sim.py --live                      live side-by-side window with controls
  python sim.py --save compare.mp4          same animation saved as MP4 (for slides)
  python sim.py --report                    many seeds headless: tables, sweeps, charts, CSV/Excel

Common options
  --scenario quiet|normal|rain|peak   starting scenario (default normal)
  --riders N  --rate ORDERS_PER_HOUR  --rain   override the scenario
  --seed N            day to show in --live/--save (default 3)
  --seeds N           random days averaged in --report (default 20)
  --router auto|osm|straight   travel times (auto = OpenStreetMap if available)
  --hold MIN          Hold & combine: max minutes to hold an order
  --speed MIN         sim minutes per animation frame (default 2)

Every assumption lives in dispatch/config.py.
"""
import argparse
import sys

from dispatch import SCENARIOS, get_router, scenario_cfg


def build_cfg(a):
    over = {}
    if a.riders:
        over["riders"] = a.riders
    if a.rate:
        over["rate"] = a.rate
    if a.rain:
        over["rain"] = True
    if a.router:
        over["router"] = a.router
    if a.hold is not None:
        over["hold"] = a.hold
    return scenario_cfg(a.scenario, **over)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="open the live comparison window")
    mode.add_argument("--save", metavar="FILE.mp4", help="save the comparison as a video")
    mode.add_argument("--report", action="store_true", help="headless tables, sweeps, charts (default)")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="normal")
    ap.add_argument("--riders", type=int)
    ap.add_argument("--rate", type=float, help="average orders per hour")
    ap.add_argument("--rain", action="store_true")
    ap.add_argument("--router", choices=["auto", "osm", "straight"])
    ap.add_argument("--hold", type=float)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--speed", type=float, default=2.0, help="sim minutes per animation frame")
    ap.add_argument("--minutes", type=float, help="--save: only this many sim minutes")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--out", default="out", help="--report output folder")
    ap.add_argument("--quick", action="store_true", help="--report: fast smoke run")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-stress", action="store_true")
    a = ap.parse_args(argv)

    cfg = build_cfg(a)
    router = get_router(cfg, verbose=True)
    if router.name != "osm":
        print("NOTE: travel times use the STRAIGHT-LINE fallback, not real streets.", file=sys.stderr)

    if a.live:
        from dispatch.live import run_live
        run_live(cfg, seed=a.seed, speed=a.speed)
    elif a.save:
        from dispatch.live import save_video
        save_video(cfg, a.seed, a.save, speed=a.speed, fps=a.fps, minutes=a.minutes)
    else:
        from dispatch.report import report
        report(seeds=a.seeds, out=a.out, router=a.router, sweep=not a.no_sweep,
               stress=not a.no_stress, quick=a.quick)


if __name__ == "__main__":
    main()
