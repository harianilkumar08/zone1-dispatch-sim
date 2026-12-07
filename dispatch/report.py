"""
Headless report: every dispatch rule on identical seeded days, across scenarios,
stress tests and fleet sizes. Console tables + CSV / Excel / PNG exports.

    from dispatch.report import report
    tables = report(seeds=20, out="out", router="straight")

Every (cfg, seed) pair is one job: run_day() runs all rules on the same orders,
so rule differences can be compared *paired* (same day, same orders), which
removes most of the day-to-day noise from the comparison.

Jobs are spread over processes with the 'spawn' context; each worker builds its
router once (get_router caches per process). Identical (cfg, seed) jobs requested
by several studies (e.g. the normal scenario and the stress baseline) run once.
"""
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

from .config import SCENARIOS, STRESS, Cfg, scenario_cfg
from .orders import gen_orders
from .routing import get_router, latlon
from .rules import RULES

RULE_NAMES = [R.name for R in RULES]
# one fixed colour + marker per rule, used in every chart
_PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
RULE_COLOR = {n: _PALETTE[i % len(_PALETTE)] for i, n in enumerate(RULE_NAMES)}
RULE_MARKER = {n: _MARKERS[i % len(_MARKERS)] for i, n in enumerate(RULE_NAMES)}
BASE_RULE = "Nearest rider"

# fleet sizes swept per scenario (full run, quick run)
SWEEP = {
    "quiet": (range(4, 15), range(4, 15, 3)),
    "normal": (range(8, 25), range(8, 25, 4)),
    "rain": (range(12, 33), range(12, 33, 4)),
    "peak": (range(20, 45), range(20, 45, 6)),
}
SWEEP_DEFAULT = (range(4, 31, 2), range(4, 31, 6))   # for any scenario added later

METRICS = ["on_time", "avg_min", "p50_min", "p90_min", "max_min", "avg_late_min", "util",
           "km_per_order", "batched", "rider_cost_per_order", "margin_per_order",
           "undelivered", "orders", "shift_h"]


# ---------------------------------------------------------------------------- worker
def _work(job):
    """Module-level so 'spawn' workers can import it. job = (key, cfg, seed)."""
    from . import run_day
    key, cfg, seed = job
    t0 = time.time()
    res = run_day(cfg, seed, router=get_router(cfg))
    return key, seed, res, time.time() - t0


def _cfg_key(cfg):
    return repr(cfg)


def _run_jobs(jobs, workers):
    """jobs: dict {(cfg_key, seed): cfg}. Returns {(cfg_key, seed): {rule: metrics}}."""
    todo = [(k[0], cfg, k[1]) for k, cfg in jobs.items()]
    # heaviest first (more riders and more demand take longer) for better packing
    todo.sort(key=lambda j: -(j[1].rate * (1.3 if j[1].rain else 1.0)))
    out, n, t0 = {}, len(todo), time.time()

    def progress(i):
        el = time.time() - t0
        eta = el / i * (n - i) if i else 0
        sys.stdout.write(f"\r  simulating: {i}/{n} days x {len(RULE_NAMES)} rules "
                         f"[{el:5.0f}s elapsed, ~{eta:4.0f}s left]   ")
        sys.stdout.flush()

    progress(0)
    if workers <= 1:
        for i, j in enumerate(todo, 1):
            key, seed, res, _ = _work(j)
            out[(key, seed)] = res
            progress(i)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for i, (key, seed, res, _) in enumerate(pool.imap_unordered(_work, todo, chunksize=1), 1):
                out[(key, seed)] = res
                progress(i)
    sys.stdout.write("\n")
    return out, time.time() - t0


# ---------------------------------------------------------------------------- stats
def _ci(x):
    """Half-width of a 95% normal CI on the mean: 1.96 * SE."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(1.96 * x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


def _summarise(df, by):
    """Mean of every metric per group, CIs on the key ones, and paired diffs vs BASE_RULE."""
    rows = []
    for keys, g in df.groupby(by, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = df
        for k, v in zip(by, keys):
            if k != "rule":
                base = base[base[k] == v]
        base = base[base["rule"] == BASE_RULE].set_index("seed")
        gi = g.set_index("seed")
        d_on = (gi["on_time"] - base["on_time"].reindex(gi.index)).values
        d_avg = (gi["avg_min"] - base["avg_min"].reindex(gi.index)).values
        r = dict(zip(by, keys))
        r["seeds"] = len(g)
        for m in METRICS:
            r[m] = float(g[m].mean())
        r["on_time_ci95"] = _ci(g["on_time"])
        r["avg_min_ci95"] = _ci(g["avg_min"])
        r["margin_ci95"] = _ci(g["margin_per_order"])
        r["on_time_vs_nearest"] = float(np.nanmean(d_on)) if len(base) else float("nan")
        r["on_time_vs_nearest_ci95"] = _ci(d_on) if len(base) else float("nan")
        r["avg_min_vs_nearest"] = float(np.nanmean(d_avg)) if len(base) else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def _pm(v, ci, fmt="{:.1f}"):
    if ci is None or (isinstance(ci, float) and math.isnan(ci)):
        return fmt.format(v)
    return f"{fmt.format(v)} ±{fmt.format(ci)}"


def _signed(v, ci):
    if isinstance(v, float) and math.isnan(v):
        return ""
    s = f"{v:+.1f}"
    return s if (isinstance(ci, float) and math.isnan(ci)) else f"{s} ±{ci:.1f}"


def _print_table(df, cols, widths, heads):
    line = "".join(f"{h:<{w}}" if i == 0 else f"{h:>{w}}" for i, (h, w) in enumerate(zip(heads, widths)))
    print(line)
    print("-" * len(line))
    for _, r in df.iterrows():
        cells = [c(r) if callable(c) else r[c] for c in cols]
        print("".join(f"{str(v):<{w}}" if i == 0 else f"{str(v):>{w}}"
                      for i, (v, w) in enumerate(zip(cells, widths))))


# ---------------------------------------------------------------------------- charts
def _style(ax):
    ax.grid(True, color="#dddddd", lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#444444", labelsize=9)


def _small_multiples(sweep, ycol, ylabel, title, path, hline=None, ylim=None, need=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scen = list(dict.fromkeys(sweep["scenario"]))
    ncol = 2
    nrow = math.ceil(len(scen) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 4.4 * nrow + 0.9), squeeze=False)
    for ax, sc in zip(axes.flat, scen):
        s = sweep[sweep["scenario"] == sc]
        p = SCENARIOS.get(sc, {})
        for rule in RULE_NAMES:
            g = s[s["rule"] == rule].sort_values("riders")
            if g.empty:
                continue
            ax.plot(g["riders"], g[ycol], color=RULE_COLOR[rule], marker=RULE_MARKER[rule],
                    ms=5, lw=2, label=rule)
        if hline is not None:
            ax.axhline(hline, color="#555555", ls="--", lw=1)
            ax.text(s["riders"].min(), hline, f" {hline:g}% target", va="bottom", ha="left",
                    fontsize=8, color="#555555")
        rain = " (rain: x1.3 demand, x0.85 speed)" if p.get("rain") else ""
        sub = f"{sc.capitalize()}: {p.get('rate', '?')} orders/h, {p.get('profile', '')}{rain}"
        n = need[need["scenario"] == sc] if need is not None else need
        if n is not None and len(n) and n["riders_needed_n"].min() < 1e9:
            lo = int(n["riders_needed_n"].min())
            who = list(n[n["riders_needed_n"] == lo]["rule"])
            who = "all rules" if len(who) == len(n) else ", ".join(who)
            if hline is not None:
                sub += f"\nfewest riders reaching 95%: {lo} ({who})"
            else:
                sub += "\n(ring = smallest fleet reaching 95% on-time for that rule)"
            for _, h in n[n["riders_needed_n"] < 1e9].iterrows():
                pt = s[(s["rule"] == h["rule"]) & (s["riders"] == h["riders_needed_n"])]
                ax.plot(pt["riders"], pt[ycol], "o", ms=13, mfc="none", mec=RULE_COLOR[h["rule"]], mew=2)
        ax.set_title(sub, fontsize=10.5, loc="left")
        ax.set_xlabel("Riders on shift")
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        _style(ax)
    for ax in list(axes.flat)[len(scen):]:
        ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=13, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _scenario_bars(scen, path, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(scen["scenario"]))
    rules = [r for r in RULE_NAMES if r in set(scen["rule"])]
    w = 0.8 / len(rules)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, rule in enumerate(rules):
        g = scen[scen["rule"] == rule].set_index("scenario").reindex(names)
        x = np.arange(len(names)) + (i - (len(rules) - 1) / 2) * w
        ax.bar(x, g["on_time"], w * 0.92, color=RULE_COLOR[rule], label=rule,
               yerr=[np.minimum(g["on_time_ci95"], g["on_time"]),
                     np.minimum(g["on_time_ci95"], 100 - g["on_time"])], ecolor="#333333", capsize=2.5, error_kw=dict(lw=0.8))
    labels = []
    for sc in names:
        p = SCENARIOS.get(sc, {})
        labels.append(f"{sc.capitalize()}\n{p.get('rate', '?')} orders/h, {p.get('riders', '?')} riders"
                      + ("\nrain" if p.get("rain") else ""))
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.axhline(95, color="#555555", ls="--", lw=1)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Delivered within 60 min (%)")
    ax.set_title(f"On-time rate by scenario and dispatch rule (mean of {seeds} days, 95% CI)",
                 loc="left", fontsize=12)
    _style(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- exports
def _sample_orders(router_name, seed=0):
    from . import make_sims
    cfg = scenario_cfg("normal", router=router_name)
    router = get_router(cfg)
    orders = gen_orders(cfg, seed)
    sims = make_sims(cfg, seed, router=router, orders=orders)
    for s in sims:
        s.run()

    def clock(m):
        t = cfg.open_hour * 60 + m
        return f"{int(t // 60) % 24:02d}:{int(t % 60):02d}"

    rows = []
    for i, o in enumerate(orders):
        pl, po = latlon(o.px, o.py)
        dl, do = latlon(o.dx, o.dy)
        r = dict(order_id=o.id, placed=clock(o.t), placed_min=round(o.t, 1),
                 pickup_area=o.parea, pickup_lat=round(pl, 5), pickup_lon=round(po, 5),
                 drop_area=o.darea, drop_lat=round(dl, 5), drop_lon=round(do, 5),
                 straight_km=round(math.hypot(o.px - o.dx, o.py - o.dy), 2),
                 road_km=round(router.km(o.pickup, o.drop), 2),
                 ride_min=round(router.tt(o.pickup, o.drop), 1),
                 deadline=clock(o.deadline))
        for s in sims:
            so = s.orders[i]
            mins = so.delivered - o.t if so.delivered is not None else None
            r[f"min | {s.label}"] = round(mins, 1) if mins is not None else None
            r[f"on_time | {s.label}"] = bool(mins is not None and mins <= cfg.sla + 1e-9)
        rows.append(r)
    return pd.DataFrame(rows)


def _excel(tables, path):
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True)
            for j, col in enumerate(df.columns, 1):
                vals = df[col].head(500).map(lambda v: f"{v:.2f}" if isinstance(v, float) else str(v))
                width = max([len(str(col))] + vals.str.len().tolist())
                ws.column_dimensions[get_column_letter(j)].width = min(48, width + 2)
                if df[col].dtype.kind == "f":
                    for cell in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        cell[0].number_format = "0.00"


# ---------------------------------------------------------------------------- main entry
def report(seeds=20, out="out", router=None, scenarios=None, sweep=True, stress=True,
           workers=None, quick=False):
    """Run the full comparison and write tables/charts to `out`.

    seeds      random days per configuration (all rules share each day's orders)
    router     'osm' | 'straight' | 'auto'; None = Cfg default
    scenarios  subset of config.SCENARIOS names (default: all)
    sweep      run the per-scenario fleet-size sweep
    stress     run config.STRESS on top of 'normal'
    workers    processes (default: all cores; 1 = run in this process)
    quick      smoke test: at most 3 seeds and a coarse sweep
    Returns a dict of DataFrames (same names as the CSV files / Excel sheets).
    """
    T0 = time.time()
    if quick:
        seeds = min(seeds, 3)
    seeds = list(range(seeds))
    scenarios = list(scenarios or SCENARIOS)
    workers = workers or os.cpu_count() or 1
    os.makedirs(out, exist_ok=True)
    over = {} if router is None else {"router": router}

    r = get_router(Cfg(**over))
    print("=" * 78)
    print(f"Zone 1 one-hour delivery: dispatch rule comparison")
    print(f"Router: {r.describe()}")
    if getattr(r, "fallback_reason", ""):
        print(f"  note: {r.fallback_reason.strip()}")
    print(f"{len(seeds)} seeded days per configuration, {workers} worker processes"
          + (" (quick mode)" if quick else ""))
    print("=" * 78)

    # ---- collect jobs: tag rows -> (cfg_key, seed)
    jobs, tags = {}, []

    def add(study, scenario, case, cfg):
        k = _cfg_key(cfg)
        for s in seeds:
            jobs.setdefault((k, s), cfg)
        tags.append((study, scenario, case, cfg, k))

    for sc in scenarios:
        add("scenario", sc, "", scenario_cfg(sc, **over))
    if stress:
        for case, ev in STRESS.items():
            add("stress", "normal", case, scenario_cfg("normal", events=tuple(ev), **over))
    if sweep:
        for sc in scenarios:
            full, coarse = SWEEP.get(sc, SWEEP_DEFAULT)
            for n in (coarse if quick else full):
                add("sweep", sc, "", scenario_cfg(sc, riders=n, **over))
    n_req = len(tags) * len(seeds)
    print(f"{n_req} configuration-days requested, {len(jobs)} unique after de-duplication")
    res, sim_s = _run_jobs(jobs, workers)

    # ---- raw per-seed rows
    rows = []
    for study, sc, case, cfg, k in tags:
        for s in seeds:
            for rule, m in res[(k, s)].items():
                rows.append(dict(study=study, scenario=sc, case=case, riders=cfg.riders,
                                 rate=cfg.rate, rain=cfg.rain, seed=s, rule=rule,
                                 **{x: m[x] for x in METRICS}))
    raw = pd.DataFrame(rows)
    tables = {}

    # ---- 1. scenarios
    sraw = raw[raw.study == "scenario"]
    scen = _summarise(sraw, ["scenario", "rule"])
    scen.insert(2, "riders", scen["scenario"].map(lambda s: scenario_cfg(s).riders))
    scen.insert(3, "rate", scen["scenario"].map(lambda s: scenario_cfg(s).rate))
    tables["scenario_results"] = scen
    print(f"\n1. SCENARIOS: mean of {len(seeds)} days; ± is a 95% CI across days. "
          f"'vs nearest' = paired difference in on-time points vs '{BASE_RULE}' on the same days.")
    for sc in scenarios:
        p = SCENARIOS[sc]
        g = scen[scen.scenario == sc]
        print(f"\n== {sc.upper()}: {p['rate']} orders/h ({p['profile']}), {p['riders']} riders"
              + (", rain all day" if p.get("rain") else "") + f", ~{g['orders'].iloc[0]:.0f} orders/day ==")
        _print_table(
            g,
            ["rule", lambda r: _pm(r.on_time, r.on_time_ci95),
             lambda r: "" if r.rule == BASE_RULE else _signed(r.on_time_vs_nearest, r.on_time_vs_nearest_ci95),
             lambda r: f"{r.avg_min:.1f}", lambda r: f"{r.p90_min:.1f}", lambda r: f"{r.util:.0f}",
             lambda r: f"{r.km_per_order:.2f}", lambda r: f"{r.batched:.0f}",
             lambda r: f"{r.rider_cost_per_order:.2f}", lambda r: f"{r.margin_per_order:.2f}",
             lambda r: f"{r.undelivered:.1f}"],
            [20, 14, 14, 9, 9, 7, 8, 8, 12, 10, 9],
            ["rule", "on-time %", "vs nearest", "avg min", "p90 min", "util%", "km/ord", "batch%",
             "£rider/ord", "£margin", "undeliv"])
    _scenario_bars(scen, os.path.join(out, "scenario_on_time.png"), len(seeds))

    # ---- 2. stress
    if stress:
        traw = raw[raw.study == "stress"]
        st = _summarise(traw, ["case", "rule"])
        base = traw[traw.case == "baseline"].set_index(["rule", "seed"])
        drops, dci, dav = [], [], []
        for _, r in st.iterrows():
            g = traw[(traw.case == r.case) & (traw.rule == r.rule)].set_index(["rule", "seed"])
            d = (g["on_time"] - base["on_time"].reindex(g.index)).values
            a = (g["avg_min"] - base["avg_min"].reindex(g.index)).values
            drops.append(float(np.mean(d))); dci.append(_ci(d)); dav.append(float(np.mean(a)))
        st["on_time_change"] = drops
        st["on_time_change_ci95"] = dci
        st["avg_min_change"] = dav
        tables["stress_results"] = st
        print(f"\n2. STRESS TESTS on the normal scenario ({SCENARIOS['normal']['riders']} riders). "
              f"'change' = paired difference vs the baseline day (on-time points / minutes).")
        cases = list(STRESS)
        for case in cases:
            g = st[st.case == case]
            print(f"\n-- {case} --")
            _print_table(
                g,
                ["rule", lambda r: _pm(r.on_time, r.on_time_ci95),
                 lambda r: "" if r.case == "baseline" else _signed(r.on_time_change, r.on_time_change_ci95),
                 lambda r: f"{r.avg_min:.1f}",
                 lambda r: "" if r.case == "baseline" else f"{r.avg_min_change:+.1f}",
                 lambda r: f"{r.p90_min:.1f}", lambda r: f"{r.margin_per_order:.2f}"],
                [20, 14, 14, 9, 9, 9, 9],
                ["rule", "on-time %", "change", "avg min", "change", "p90 min", "£margin"])

    # ---- 3. fleet sweep
    if sweep:
        wraw = raw[raw.study == "sweep"]
        sw = _summarise(wraw, ["scenario", "riders", "rule"])
        tables["fleet_sweep"] = sw
        need_rows = []
        for sc in scenarios:
            s = sw[sw.scenario == sc]
            top = int(s.riders.max())
            for rule in RULE_NAMES:
                g = s[s.rule == rule].sort_values("riders")
                ok = g[g.on_time >= 95.0]
                if len(ok):
                    h = ok.iloc[0]
                    need_rows.append(dict(scenario=sc, rule=rule, riders_needed=str(int(h.riders)),
                                          riders_needed_n=int(h.riders), on_time=h.on_time,
                                          on_time_ci95=h.on_time_ci95, avg_min=h.avg_min,
                                          util=h.util, rider_cost_per_order=h.rider_cost_per_order,
                                          margin_per_order=h.margin_per_order))
                else:
                    need_rows.append(dict(scenario=sc, rule=rule, riders_needed=f">{top}",
                                          riders_needed_n=10 ** 9, on_time=float("nan"),
                                          on_time_ci95=float("nan"), avg_min=float("nan"),
                                          util=float("nan"), rider_cost_per_order=float("nan"),
                                          margin_per_order=float("nan")))
        need = pd.DataFrame(need_rows)
        print(f"\n3. FLEET SWEEP: on-time % (mean of {len(seeds)} days) by riders on shift")
        for sc in scenarios:
            s = sw[sw.scenario == sc]
            piv = s.pivot(index="riders", columns="rule", values="on_time")[
                [r for r in RULE_NAMES if r in set(s.rule)]]
            print(f"\n== {sc.upper()} ({SCENARIOS[sc]['rate']} orders/h"
                  + (", rain" if SCENARIOS[sc].get("rain") else "") + ") ==")
            print(f"{'riders':<8}" + "".join(f"{c[:18]:>20}" for c in piv.columns))
            for n, row in piv.iterrows():
                print(f"{n:<8}" + "".join(f"{v:>20.1f}" for v in row.values))
        print("\nRiders needed for >=95% on-time (smallest swept fleet whose mean reaches 95%), "
              "and £ margin per order at that fleet:")
        hdr = f"{'rule':<22}" + "".join(f"{sc:>16}" for sc in scenarios)
        print(hdr); print("-" * len(hdr))
        for rule in RULE_NAMES:
            cells = []
            for sc in scenarios:
                h = need[(need.scenario == sc) & (need.rule == rule)].iloc[0]
                cells.append(h.riders_needed if h.riders_needed.startswith(">")
                             else f"{h.riders_needed} (£{h.margin_per_order:.2f})")
            print(f"{rule:<22}" + "".join(f"{c:>16}" for c in cells))
        tables["riders_needed"] = need.drop(columns="riders_needed_n")
        _small_multiples(sw, "on_time", "Delivered within 60 min (%)",
                         f"On-time rate vs fleet size, by dispatch rule (mean of {len(seeds)} days per point)",
                         os.path.join(out, "fleet_sweep.png"), hline=95, ylim=(0, 102), need=need)
        _small_multiples(sw, "rider_cost_per_order", "Rider cost per order (£)",
                         f"Rider cost per order vs fleet size (£{Cfg().rider_cost_h:.0f}/rider-hour, "
                         f"£{Cfg().price:.0f} fee; mean of {len(seeds)} days)",
                         os.path.join(out, "fleet_cost.png"), need=need)

    # ---- 4. exports
    tables["per_seed_results"] = raw
    rname = over.get("router", Cfg().router)
    tables["sample_orders"] = _sample_orders(rname)
    for name, df in tables.items():
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False,
                  float_format=None if name == "sample_orders" else "%.4f")
    _excel(tables, os.path.join(out, "results.xlsx"))
    total = time.time() - T0
    print(f"\nWrote {', '.join(f'{n}.csv' for n in tables)}, results.xlsx, scenario_on_time.png"
          + (", fleet_sweep.png, fleet_cost.png" if sweep else "") + f" to {out}/")
    print(f"Runtime: {total:.0f}s total ({sim_s:.0f}s simulating {len(jobs)} days x "
          f"{len(RULE_NAMES)} rules on {workers} processes)")
    tables["_runtime_s"] = pd.DataFrame([dict(total_s=total, simulate_s=sim_s, unique_days=len(jobs),
                                              workers=workers, router=r.describe())])
    return tables


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="out")
    ap.add_argument("--router", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-stress", action="store_true")
    a = ap.parse_args()
    report(a.seeds, a.out, a.router, sweep=not a.no_sweep, stress=not a.no_stress,
           workers=a.workers, quick=a.quick)
