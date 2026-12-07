"""
Live side-by-side view: the five dispatch rules run on identical orders and race.

    run_live(cfg, seed=3, speed=2.0)          interactive window with controls
    save_video(cfg, seed, "out/day.mp4")      same drawing, headless, to MP4

One matplotlib figure (16 x 9 in): five map panels (one per rule, same scale),
a scoreboard, a legend line and, in the live window, a control strip
(matplotlib.widgets: play/pause, restart, seed, rider offline, speed, riders,
orders per hour, rain, scenario). Every frame steps each Sim by the same number
of cfg.dt steps and updates existing artists in place (set_offsets /
set_segments), so nothing is re-plotted.
"""
import bisect
import time

import numpy as np

import matplotlib
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from .config import AREAS, BOX, SCENARIOS, THAMES, OfflineEvent
from .engine import OFFLINE, REPOS, TRAVEL, stop_xy
from .orders import raining
from .routing import get_router, xy

# ---------------------------------------------------------------- look
C_IDLE, C_ONE, C_TWO, C_OFF = "#2f6fb5", "#f08c00", "#7b3fb5", "#a0a0a0"
C_WAIT, C_DROP = "#d62728", "#2a9d3a"
C_ROUTE, C_REPOS = "#555555", "#7fa8d6"
C_THAMES, C_LAND, C_STREET = "#a9cdea", "#f7f5f0", "#d2cdc2"
C_LEAD, C_LEAD_BG = "#c9a227", "#fbf1cf"
C_HUB = "#8a8a8a"
MAP_LABELS = ["Mayfair / Bond St", "Soho / Regent St", "Knightsbridge / Sloane St", "City / Barbican",
              "Marylebone", "South Bank / Southwark", "Seven Dials / Covent Garden"]
EMPTY = np.empty((0, 2))


def _clock(cfg, t):
    m = int(round(cfg.open_hour * 60 + t))
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def _remaining_path(r, now):
    """Rider position followed by the rest of its current leg polyline."""
    leg = r.leg
    if leg is None:
        return None
    total = leg.cum[-1]
    s = leg.frac(now) * total if total > 0 else total
    i = bisect.bisect_right(leg.cum, s)
    return [(r.x, r.y)] + list(leg.pts[i:])


def _street_segments(router):
    bs = getattr(router, "background_segments", None)
    if bs is None:
        return None
    try:
        bs = bs() if callable(bs) else bs
        segs = [np.asarray(s, float) for s in bs]
        return [s for s in segs if s.ndim == 2 and len(s) >= 2] or None
    except Exception:  # noqa: BLE001 - background is decoration only
        return None


_STREET_IMG = {}


def _street_image(router, segs, px=1600):
    """Street network pre-rendered once to an RGBA image (drawing tens of thousands of
    segments in five panels on every full redraw / video frame would be slow)."""
    key = id(router)
    if key not in _STREET_IMG:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        h = px * BOX[1] / BOX[0]
        f = Figure(figsize=(px / 100, h / 100), dpi=100)
        FigureCanvasAgg(f)
        a = f.add_axes([0, 0, 1, 1])
        a.set_xlim(0, BOX[0]); a.set_ylim(0, BOX[1]); a.set_axis_off()
        f.patch.set_alpha(0)
        a.add_collection(LineCollection(segs, colors=C_STREET, linewidths=0.7))
        f.canvas.draw()
        _STREET_IMG[key] = np.asarray(f.canvas.buffer_rgba()).copy()
    return _STREET_IMG[key]


class LiveView:
    """Owns the figure, the five sims and (optionally) the widgets."""

    def __init__(self, cfg, seed=3, speed=2.0, controls=True, interactive=False, dpi=100, blit=None, router=None):
        self.base_cfg = cfg.with_(paths=True)
        self.cfg = self.base_cfg
        self.seed = int(seed)
        self.speed = float(speed)
        self.profile = cfg.profile
        self.controls = controls
        self.playing = True
        self.message = ""
        self._pending = None          # time of last slider move awaiting a restart
        self._suspend = False         # ignore widget callbacks while we set them programmatically
        self._acc = 0.0
        self.frame_times = []
        # blitting: static background (maps, labels, widgets) is cached; only moving artists are
        # redrawn each frame. Off for savefig/video, where animated artists would be skipped.
        self.blit = interactive if blit is None else blit
        self._bg = None
        self.router = router or get_router(self.cfg)
        self.scenario = self._match_scenario(cfg)

        if interactive:
            import matplotlib.pyplot as plt
            self.fig = plt.figure(figsize=(16, 9), dpi=dpi)
            try:
                self.fig.canvas.manager.set_window_title("Zone 1 one-hour delivery: dispatch rules live")
            except Exception:  # noqa: BLE001
                pass
        else:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            self.fig = Figure(figsize=(16, 9), dpi=dpi)
            FigureCanvasAgg(self.fig)
        self.fig.patch.set_facecolor("white")
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        self._build_static()
        if controls:
            self._build_controls()
        self.restart()

    # ------------------------------------------------------------ sims
    @staticmethod
    def _match_scenario(cfg):
        for name, p in SCENARIOS.items():
            if all(getattr(cfg, k) == v for k, v in p.items()):
                return name
        return "custom"

    def restart(self):
        from . import make_sims
        self.sims = make_sims(self.cfg, self.seed, router=self.router)
        self.n_orders = len(self.sims[0].orders)
        self.T = self.cfg.hours * 60.0
        self.limit = self.T + self.cfg.drain
        self._acc = 0.0
        self.message = ""
        self._pending = None
        self._reset_dynamic()
        self._mark_animated()
        self.render()
        self._bg = None                  # titles changed: next screen update is a full draw

    @property
    def now(self):
        return self.sims[0].now

    def finished(self):
        return all(s.done() for s in self.sims) or self.now >= self.limit - 1e-9

    def advance(self, minutes):
        """Step every sim by `minutes` of sim time (accumulating fractions of cfg.dt)."""
        self._acc += minutes
        n = int(self._acc / self.cfg.dt + 1e-9)
        self._acc -= n * self.cfg.dt
        for _ in range(n):
            if self.finished():
                break
            for s in self.sims:
                s.step()

    def knock_offline(self):
        """Same rider goes offline in all five sims at the same moment."""
        ids = set()
        for s in self.sims:
            before = len(s.offline_log)
            s._offline(OfflineEvent(time=s.now, n_riders=1, stall=15.0), s.now)
            ids |= {e[1] for e in s.offline_log[before:]}
        if ids:
            self.message = (f"Rider {', '.join(f'#{i}' for i in sorted(ids))} went offline at "
                            f"{_clock(self.cfg, self.now)} in all five rules (stuck 15 min, then "
                            f"finishes parcels on board)")
        else:
            self.message = "No active riders left to take offline"
        self.render()

    # ------------------------------------------------------------ static layout
    def _build_static(self):
        fig, cfg = self.fig, self.cfg
        self.title = fig.text(0.5, 0.972, "", ha="center", va="center", fontsize=15, weight="bold",
                              color="#222")
        self.subtitle = fig.text(0.5, 0.943, "", ha="center", va="center", fontsize=10, color="#555")

        # five maps + scoreboard in a 2 x 3 grid; scoreboard top right
        y_top, y_bot = 0.895, (0.175 if self.controls else 0.075)
        gap = 0.035
        h = (y_top - y_bot - gap) / 2
        k = (9 / 16) * (BOX[0] / BOX[1])           # map width per unit of height (figure fractions)
        mx, g = 0.012, 0.022
        w = min(h * k, (0.992 - mx - 2 * g - 0.345) / 2)   # leave the scoreboard >= 0.345 wide
        if w < h * k:                                # height-limited: shrink and centre vertically
            pad = (h - w / k)
            h = w / k
            y_top -= pad
        xs = [mx, mx + w + g]
        bx = mx + 2 * (w + g)
        bw = 0.992 - bx
        xs.append(bx + (bw - w) / 2)
        slots = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
        self.map_axes = []
        for r, c in slots:
            y = y_top - (r + 1) * h - r * gap
            ax = fig.add_axes([xs[c], y, w, h])
            self.map_axes.append(ax)
        self.board = fig.add_axes([bx, y_top - h, bw, h])
        self.board.set_axis_off()
        self.board.set_xlim(0, 1); self.board.set_ylim(0, 1); self.board.set_autoscale_on(False)

        streets = _street_segments(self.router)
        th = np.array([xy(*p) for p in THAMES])
        self.panels = []
        for ax in self.map_axes:
            ax.set_xlim(0, BOX[0]); ax.set_ylim(0, BOX[1]); ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor(C_LAND)
            for sp in ax.spines.values():
                sp.set_color("#bbbbbb"); sp.set_linewidth(1.0)
            if streets:
                ax.imshow(_street_image(self.router, streets), extent=(0, BOX[0], 0, BOX[1]), origin="upper",
                          zorder=0.5, interpolation="antialiased")
                ax.set_xlim(0, BOX[0]); ax.set_ylim(0, BOX[1])
            ax.plot(th[:, 0], th[:, 1], color=C_THAMES, lw=6, solid_capstyle="round", zorder=0.6)
            for name in MAP_LABELS:
                a = next(a for a in AREAS if a[0] == name)
                x, y = xy(a[1], a[2])
                ax.text(x, y - 0.32, name.split(" / ")[0], fontsize=6.5, color="#9a958a", ha="center",
                        va="top", zorder=0.7, style="italic")
            p = dict(ax=ax)
            p["repos"] = LineCollection([], colors=C_REPOS, linewidths=0.9, linestyles=(0, (2, 2)), zorder=2)
            p["route"] = LineCollection([], colors=C_ROUTE, linewidths=0.8, alpha=0.75, zorder=2.1)
            ax.add_collection(p["repos"]); ax.add_collection(p["route"])
            p["drops"] = ax.scatter([], [], marker="^", s=34, c=C_DROP, edgecolors="white", linewidths=0.4,
                                    zorder=3)
            p["wait"] = ax.scatter([], [], marker="s", s=32, c=C_WAIT, edgecolors="white", linewidths=0.4,
                                   zorder=4)
            p["riders"] = ax.scatter([], [], s=58, c=C_IDLE, edgecolors="#222", linewidths=0.6, zorder=5)
            p["title"] = ax.set_title("", fontsize=11, loc="left", pad=4)
            p["badge"] = ax.text(0.99, 0.985, "", transform=ax.transAxes, ha="right", va="top", fontsize=9,
                                 weight="bold", color="#6b5310", zorder=7,
                                 bbox=dict(boxstyle="round,pad=0.25", fc=C_LEAD_BG, ec=C_LEAD, lw=1))
            p["frame"] = Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=C_LEAD, lw=3.0,
                                   zorder=8, clip_on=False, visible=False)
            ax.add_patch(p["frame"])
            p["hubs"] = []
            self.panels.append(p)

        self._build_board()
        self._build_legend()

    def _build_board(self):
        b = self.board
        b.add_patch(Rectangle((0, 0), 1, 1, transform=b.transAxes, fc="#fafafa", ec="#cccccc", lw=1,
                              zorder=0))
        self.t_clock = b.text(0.035, 0.955, "", fontsize=28, weight="bold", va="top", color="#222",
                              family="DejaVu Sans Mono")
        self.t_phase = b.text(0.36, 0.935, "", fontsize=9.5, va="top", color="#555", linespacing=1.35)
        self.t_rain = b.text(0.965, 0.945, "RAIN", fontsize=10, weight="bold", va="top", ha="right",
                             color="white", visible=False,
                             bbox=dict(boxstyle="round,pad=0.3", fc="#3a78c2", ec="none"))
        self.t_router = b.text(0.035, 0.79, "", fontsize=8.3, va="top", color="#444", wrap=False,
                               linespacing=1.3)
        # table
        self.cols = [("", 0.035, "left"), ("Rule", 0.07, "left"), ("On-time", 0.49, "right"),
                     ("Avg min", 0.60, "right"), ("Done", 0.68, "right"), ("Wait", 0.755, "right"),
                     ("Util", 0.84, "right"), ("£/order", 0.965, "right")]
        y0, dy = 0.635, 0.074
        for name, x, ha in self.cols:
            b.text(x, y0, name, fontsize=8.8, weight="bold", ha=ha, va="center", color="#333")
        b.plot([0.03, 0.975], [y0 - dy / 2, y0 - dy / 2], color="#999", lw=0.8)
        self.lead_bg = Rectangle((0.025, 0), 0.955, dy * 0.92, fc=C_LEAD_BG, ec=C_LEAD, lw=1, zorder=0.5)
        b.add_patch(self.lead_bg)
        self.cells = []
        for i in range(5):
            y = y0 - (i + 1) * dy
            row = [b.text(x, y, "", fontsize=9.6, ha=ha, va="center", color="#222", zorder=2)
                   for _, x, ha in self.cols]
            self.cells.append((y, row))
        self.row_y0, self.row_dy = y0, dy
        self.t_note = b.text(0.035, 0.205, "", fontsize=8.2, va="top", color="#555", linespacing=1.3)
        self.t_msg = b.text(0.035, 0.06, "", fontsize=8.4, va="center", color="#b02a2a", weight="bold")

    def _build_legend(self):
        handles = [
            Line2D([], [], ls="", marker="o", ms=8, mfc=C_IDLE, mec="#222", label="idle rider"),
            Line2D([], [], ls="", marker="o", ms=8, mfc=C_ONE, mec="#222", label="rider with 1 order"),
            Line2D([], [], ls="", marker="o", ms=8, mfc=C_TWO, mec="#222", label="rider with 2 orders"),
            Line2D([], [], ls="", marker="o", ms=8, mfc=C_OFF, mec="#222", label="offline / retiring"),
            Line2D([], [], ls="", marker="s", ms=7, mfc=C_WAIT, mec="white", label="order waiting for a rider"),
            Line2D([], [], ls="", marker="^", ms=8, mfc=C_DROP, mec="white", label="drop-off of assigned order"),
            Line2D([], [], color=C_ROUTE, lw=1.2, label="to next stop"),
            Line2D([], [], color=C_REPOS, lw=1.2, ls=(0, (2, 2)), label="riding to hub"),
            Line2D([], [], ls="", marker="o", ms=13, mfc="none", mec=C_HUB, label="staging hub (size = recent demand share)"),
        ]
        y = 0.145 if self.controls else 0.04
        self.fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y), ncol=9, frameon=False,
                        fontsize=8.8, handletextpad=0.3, columnspacing=1.3)
        if not self.controls:
            self.t_settings = self.fig.text(0.5, 0.012, "", ha="center", va="bottom", fontsize=8.5,
                                            color="#777")

    def _reset_dynamic(self):
        """Per-run artists: staging hub circles (depend on the rule's stager)."""
        for p, s in zip(self.panels, self.sims):
            for c in p["hubs"]:
                c.remove()
            p["hubs"] = []
            st = s.rule.stager
            if st is not None:
                for hx, hy in st.hubs:
                    c = Circle((hx, hy), 0.1, fill=False, ec=C_HUB, lw=1.0, ls=(0, (3, 2.5)), zorder=1)
                    p["ax"].add_patch(c)
                    p["hubs"].append(c)
        cfg = self.cfg
        rain = "rain all day" if cfg.rain else "dry"
        self.title.set_text("Zone 1 one-hour delivery: five dispatch rules, identical orders")
        scen = self.scenario if self.scenario != "custom" else "custom"
        self.subtitle.set_text(
            f"Scenario {scen}: {cfg.riders} riders, {cfg.rate:g} orders/h average ({cfg.profile} profile, {rain}), "
            f"{self.n_orders} orders {_clock(cfg, 0)}-{_clock(cfg, self.T)}, seed {self.seed}, "
            f"{cfg.sla:.0f}-minute promise, max {cfg.max_batch} orders per bike")
        if not self.controls:
            self.t_settings.set_text(f"{self.speed:g} sim minutes per frame")

    # ------------------------------------------------------------ per frame drawing
    def render(self):
        cfg, now = self.cfg, self.now
        stats = [s.live_stats() for s in self.sims]
        order = sorted(range(len(self.sims)), key=lambda i: (-round(stats[i]["on_time"], 6),
                                                             stats[i]["avg_min"] or 1e9))
        started = any(st["delivered"] for st in stats)
        leader = order[0] if started else None
        for i, (p, s, st) in enumerate(zip(self.panels, self.sims, stats)):
            pos, cols, segs, rsegs, drops = [], [], [], [], []
            for r in s.riders:
                pos.append((r.x, r.y))
                n = len({o.id for _, o in r.route})
                if r.stage == OFFLINE or not r.active:
                    cols.append(C_OFF)
                else:
                    cols.append(C_IDLE if n == 0 else C_ONE if n == 1 else C_TWO)
                if r.route:
                    seg = _remaining_path(r, now) if (cfg.paths and r.stage == TRAVEL) else None
                    segs.append(seg or [(r.x, r.y), stop_xy(r.route[0])])
                    drops.extend((o.dx, o.dy) for k, o in r.route if k == "D")
                elif r.stage == REPOS and r.leg is not None:
                    rsegs.append((_remaining_path(r, now) if cfg.paths else None) or [(r.x, r.y), r.leg.dest])
            wait = [(o.px, o.py) for o in s.unassigned()]
            p["riders"].set_offsets(pos if pos else EMPTY)
            p["riders"].set_facecolor(cols)
            p["route"].set_segments(segs)
            p["repos"].set_segments(rsegs)
            p["wait"].set_offsets(wait if wait else EMPTY)
            p["drops"].set_offsets(drops if drops else EMPTY)
            if p["hubs"]:
                for c, sh in zip(p["hubs"], s.rule.stager.shares(now)):
                    c.set_radius(0.12 + 1.5 * float(np.sqrt(sh)))
            rank = order.index(i) + 1
            p["title"].set_text(f"{s.label}    on-time {st['on_time']:.0f}%    avg {st['avg_min']:.0f} min"
                                if st["delivered"] else f"{s.label}    (no deliveries yet)")
            p["title"].set_color("#222")
            lead = i == leader
            p["badge"].set_text("LEADER" if lead else f"#{rank}")
            p["badge"].set_visible(started)
            p["badge"].get_bbox_patch().set(fc=C_LEAD_BG if lead else "#f2f2f2", ec=C_LEAD if lead else "#c8c8c8")
            p["badge"].set_color("#6b5310" if lead else "#666")
            p["frame"].set_visible(lead)

        # scoreboard
        closed = now >= self.T
        self.t_clock.set_text(_clock(cfg, now))
        if self.finished() and closed:
            if all(s.done() for s in self.sims):
                phase = "Day complete:\nall orders delivered"
            else:
                left = max(sum(1 for o in s.orders if o.delivered is None) for s in self.sims)
                phase = f"Stopped {cfg.drain / 60:g} h after close:\nup to {left} orders never delivered"
        elif closed:
            phase = f"Orders closed {_clock(cfg, self.T)}\nfinishing deliveries"
        else:
            phase = (f"Taking orders until {_clock(cfg, self.T)}\n"
                     f"{self.sims[0].next_i} of {self.n_orders} orders placed")
        self.t_phase.set_text(phase)
        self.t_rain.set_visible(raining(cfg, now))
        desc = self.router.describe()
        if self.router.name == "straight-line" or "fallback" in desc.lower():
            rt = "Travel times: STRAIGHT-LINE FALLBACK (no street network)\n" + desc.replace(
                "straight-line fallback: ", "")
            self.t_router.set_color("#a15c00")
        else:
            rt = "Travel times: " + desc
            self.t_router.set_color("#2d6a2d")
        why = getattr(self.router, "fallback_reason", "")
        if why:
            rt += "\n" + (why[:95] + "..." if len(why) > 98 else why)
        lines = self._wrap(rt, 84).split("\n")
        if len(lines) > 2:                        # the board has room for two lines
            lines = lines[:2]
            lines[1] = lines[1][:80].rstrip(" ,;") + " ..."
        self.t_router.set_text("\n".join(lines))

        for row, i in enumerate(order):
            st, (y, cells) = stats[i], self.cells[row]
            vals = [f"{row + 1}", self.sims[i].label,
                    f"{st['on_time']:.0f}%" if st["delivered"] else "-",
                    f"{st['avg_min']:.1f}" if st["delivered"] else "-",
                    f"{st['delivered']}", f"{st['waiting']}", f"{st['util']:.0f}%",
                    "-" if not np.isfinite(st["cost_per_order"]) else f"£{st['cost_per_order']:.2f}"]
            for t, v in zip(cells, vals):
                t.set_text(v)
                t.set_weight("bold" if i == leader else "normal")
            if i == leader:
                self.lead_bg.set_y(y - self.row_dy * 0.46)
        self.lead_bg.set_visible(leader is not None)
        online = sum(1 for r in self.sims[0].riders if r.active)
        self.t_note.set_text(
            f"Riders online {online} of {len(self.sims[0].riders)}.   On-time: delivered within {cfg.sla:.0f} min; "
            f"overdue counts as late.\n"
            f"Util: share of shift with an order.   £/order: rider pay so far (£{cfg.rider_cost_h:.0f}/h) / delivered.")
        self.t_msg.set_text(self._wrap(self.message, 80))

    @staticmethod
    def _wrap(text, width):
        import textwrap
        return "\n".join(textwrap.fill(line, width) for line in text.split("\n"))

    # ------------------------------------------------------------ blitting
    def dynamic_artists(self):
        out = []
        for p in self.panels:
            out += p["hubs"] + [p["repos"], p["route"], p["drops"], p["wait"], p["riders"], p["title"],
                                p["badge"], p["frame"]]
        out += [self.lead_bg, self.t_clock, self.t_phase, self.t_rain, self.t_note, self.t_msg]
        for _, row in self.cells:
            out += row
        return out

    def _mark_animated(self):
        for a in self.dynamic_artists():
            a.set_animated(self.blit)

    def _on_draw(self, event):
        """Full redraw happened (first show, resize, widget interaction): re-cache the background."""
        if not self.blit:
            return
        cv = self.fig.canvas
        if event is not None and event.canvas is not cv:
            return
        self._bg = cv.copy_from_bbox(self.fig.bbox)
        self._draw_dynamic()

    def _draw_dynamic(self):
        for a in self.dynamic_artists():
            self.fig.draw_artist(a)

    def update_screen(self):
        cv = self.fig.canvas
        if not self.blit:
            cv.draw_idle()
            return
        if self._bg is None:
            cv.draw_idle()
            return
        cv.restore_region(self._bg)
        self._draw_dynamic()
        cv.blit(self.fig.bbox)

    def tick(self, _frame=None):
        """One animation frame: debounce check, step, redraw the moving artists."""
        t0 = time.perf_counter()
        self._poll()
        if not self.playing:
            return []
        if not self.finished():
            self.advance(self.speed)
        self.render()
        self.update_screen()
        self.frame_times.append(time.perf_counter() - t0)
        return []

    # ------------------------------------------------------------ controls
    def _build_controls(self):
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, TextBox
        fig, cfg = self.fig, self.cfg
        bh = 0.042
        self.b_play = Button(fig.add_axes([0.010, 0.068, 0.062, bh]), "Pause", color="#e8eef6",
                             hovercolor="#d0dcec")
        self.b_restart = Button(fig.add_axes([0.077, 0.068, 0.062, bh]), "Restart", color="#eeeeee",
                                hovercolor="#dddddd")
        self.b_off = Button(fig.add_axes([0.010, 0.018, 0.129, bh]), "Rider offline", color="#f6e3e3",
                            hovercolor="#ecc8c8")
        self.tb_seed = TextBox(fig.add_axes([0.180, 0.068, 0.045, bh]), "Seed ", initial=str(self.seed))
        self.b_seed = Button(fig.add_axes([0.150, 0.018, 0.075, bh]), "Next seed", color="#eeeeee",
                             hovercolor="#dddddd")
        for b in (self.b_play, self.b_restart, self.b_off, self.b_seed):
            b.label.set_fontsize(10)

        sx, sw, sh = 0.320, 0.235, 0.026
        self.s_speed = Slider(fig.add_axes([sx, 0.098, sw, sh]), "Speed (min/frame)", 0.5, 10.0,
                              valinit=self.speed, valstep=0.25, color="#8fb3dd", initcolor="none")
        self.s_riders = Slider(fig.add_axes([sx, 0.058, sw, sh]), "Riders", 2, 50, valinit=cfg.riders,
                               valstep=1, color="#8fb3dd", initcolor="none")
        self.s_rate = Slider(fig.add_axes([sx, 0.018, sw, sh]), "Orders / hour", 6, 80, valinit=cfg.rate,
                             valstep=1, color="#8fb3dd", initcolor="none")
        for s in (self.s_speed, self.s_riders, self.s_rate):
            s.label.set_fontsize(9.5); s.valtext.set_fontsize(9.5)

        ax_rain = fig.add_axes([0.605, 0.018, 0.065, 0.092])
        self.c_rain = CheckButtons(ax_rain, ["Rain"], [cfg.rain], useblit=False)
        for t in self.c_rain.labels:
            t.set_fontsize(10)
        ax_rain.set_title("Weather", fontsize=9, pad=2)

        ax_sc = fig.add_axes([0.680, 0.018, 0.085, 0.092])
        names = list(SCENARIOS)
        active = names.index(self.scenario) if self.scenario in names else names.index("normal")
        self.r_scen = RadioButtons(ax_sc, names, active=active, activecolor="#2f6fb5", useblit=False)
        for t in self.r_scen.labels:
            t.set_fontsize(9.5)
        ax_sc.set_title("Scenario", fontsize=9, pad=2)

        fig.text(0.778, 0.066,
                 "Changing riders, orders/h, rain or scenario restarts all\n"
                 "five rules on a fresh, identical set of orders.\n"
                 "Rider offline: the same rider drops out in all five now.",
                 fontsize=8.5, color="#666", va="center", linespacing=1.4)

        self.b_play.on_clicked(self._on_play)
        self.b_restart.on_clicked(lambda _e: self._apply(restart=True))
        self.b_off.on_clicked(lambda _e: self._after(self.knock_offline))
        self.b_seed.on_clicked(self._on_next_seed)
        self.tb_seed.on_submit(self._on_seed_text)
        self.s_speed.on_changed(self._on_speed)
        self.s_riders.on_changed(self._on_param)
        self.s_rate.on_changed(self._on_param)
        self.c_rain.on_clicked(lambda _l: None if self._suspend else self._apply(restart=True, custom=True))
        self.r_scen.on_clicked(self._on_scenario)

    def _after(self, fn):
        fn()
        self.fig.canvas.draw_idle()

    def _on_play(self, _e=None):
        self.playing = not self.playing
        self.b_play.label.set_text("Pause" if self.playing else "Play")
        self.fig.canvas.draw_idle()

    def _on_speed(self, v):
        self.speed = float(v)

    def _on_param(self, _v):
        if not self._suspend:
            self._pending = time.monotonic()       # debounced: restart once the drag settles

    def _poll(self, force=False):
        if self._pending is not None and (force or time.monotonic() - self._pending > 0.4):
            self._apply(restart=True, custom=True)

    def _on_seed_text(self, text):
        if self._suspend:
            return
        try:
            self.seed = int(text.strip())
        except ValueError:
            return
        self._apply(restart=True)

    def _on_next_seed(self, _e=None):
        self.seed += 1
        self._suspend = True
        self.tb_seed.set_val(str(self.seed))
        self._suspend = False
        self._apply(restart=True)

    def _on_scenario(self, label):
        if self._suspend:
            return
        p = SCENARIOS[label]
        self._suspend = True
        self.s_riders.set_val(p["riders"])
        self.s_rate.set_val(p["rate"])
        if bool(self.c_rain.get_status()[0]) != bool(p["rain"]):
            self.c_rain.set_active(0)
        self._suspend = False
        self.profile = p["profile"]
        self.scenario = label
        self._apply(restart=True)

    def _apply(self, restart=True, custom=False):
        """Rebuild cfg from the widgets and restart the race."""
        self._pending = None
        rain = bool(self.c_rain.get_status()[0])
        self.cfg = self.base_cfg.with_(riders=int(self.s_riders.val), rate=float(self.s_rate.val),
                                       rain=rain, profile=self.profile)
        if custom:
            self.scenario = self._match_scenario(self.cfg)
        if restart:
            self.restart()
        self.fig.canvas.draw_idle()


# ---------------------------------------------------------------- entry points
def _ffmpeg():
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def run_live(cfg, seed=3, speed=2.0, interval_ms=30, router=None):
    """Open the interactive window (blocks until it is closed). Returns the LiveView."""
    import matplotlib.pyplot as plt
    if plt.get_backend().lower() in ("agg", "pdf", "svg", "ps", "template"):
        for b in ("macosx", "TkAgg", "QtAgg"):
            try:
                plt.switch_backend(b)
                break
            except Exception:  # noqa: BLE001
                continue
    view = LiveView(cfg, seed=seed, speed=speed, controls=True, interactive=True, router=router)
    # a plain canvas timer drives the frames (FuncAnimation would force a full redraw every frame)
    timer = view.fig.canvas.new_timer(interval=interval_ms)
    timer.add_callback(view.tick)
    view._timer = timer
    view.fig.canvas.mpl_connect("close_event", lambda _e: timer.stop())
    timer.start()
    plt.show()
    return view


def save_video(cfg, seed, path, speed=2.0, fps=12, minutes=None, dpi=100, bitrate=3000, verbose=True,
               router=None):
    """Render the race headless to an MP4. minutes=None: the whole day, until all orders are
    delivered or 60 minutes after orders close, whichever is first."""
    from matplotlib.animation import FFMpegWriter
    _ffmpeg()
    view = LiveView(cfg, seed=seed, speed=speed, controls=False, interactive=False, dpi=dpi, router=router)
    stop = view.T + 60.0 if minutes is None else float(minutes)
    writer = FFMpegWriter(fps=fps, bitrate=bitrate, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p"])
    n = 0
    t0 = time.perf_counter()
    with writer.saving(view.fig, str(path), dpi):
        writer.grab_frame()
        while view.now < stop - 1e-9 and not view.finished():
            view.advance(min(speed, stop - view.now))
            view.render()
            writer.grab_frame()
            n += 1
        for _ in range(fps * 2):           # hold the final scoreboard for 2 seconds
            writer.grab_frame()
    if verbose:
        dt = time.perf_counter() - t0
        print(f"saved {path}: {n} frames to {_clock(view.cfg, view.now)} in {dt:.0f}s")
    return view


if __name__ == "__main__":
    import argparse
    from .config import scenario_cfg
    ap = argparse.ArgumentParser(description="Live side-by-side dispatch view")
    ap.add_argument("--scenario", default="normal", choices=list(SCENARIOS))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--router", default="auto")
    ap.add_argument("--save", default=None, help="write MP4 here instead of opening a window")
    ap.add_argument("--minutes", type=float, default=None)
    a = ap.parse_args()
    c = scenario_cfg(a.scenario, router=a.router)
    if a.save:
        save_video(c, a.seed, a.save, speed=a.speed, minutes=a.minutes)
    else:
        run_live(c, seed=a.seed, speed=a.speed)
