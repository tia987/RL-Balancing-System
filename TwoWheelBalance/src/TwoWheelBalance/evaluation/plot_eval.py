"""Plots and a pass/fail summary from the CSV that `make eval` writes (eval_<scenario>_<date>.csv, one row per robot).

    python TwoWheelBalance/src/TwoWheelBalance/evaluation/plot_eval.py <eval.csv> [<eval2.csv> ...]
    python TwoWheelBalance/src/TwoWheelBalance/evaluation/plot_eval.py --latest logs/rsl_rl/twb
    python .../plot_eval.py run1/eval_a.csv pid/eval_b.csv --labels RL PID     (compare: same axes, one colour each)
    python .../plot_eval.py logs/rsl_rl/twb/<rl run> logs/rsl_rl/twb/<pid run>  (a folder = its newest eval_*.csv)
    python .../plot_eval.py <rl run> <pid run> --scenario slope                 (only CSVs of that scenario)
    python .../plot_eval.py <rl run> <pid run> <lqr run> --all-scenarios --labels RL PID LQR
        every scenario found in the folders: one figure per scenario + overview.png + summary.md, written to
        comparison/RL_PID_LQR/ (--compare-dir to change "comparison")

One CSV: writes next to the CSV. Several runs: writes into comparison/<labels>/ (--compare-dir). Files:
    <name>.png   panels against rider mass: reached speed, speed error, turn-rate error, pitch oscillation, torque,
                 torque reversals, falls (+ CoM offset vs speed error if the CoM was randomised)
    <name>.md    table per rider-mass group and the pass rate

A robot PASSES when it did not fall, its mean speed error is below --max-speed-error (default 0.2 m/s) and its mean
turn-rate error below --max-turn-error (default 0.3 rad/s), the definition of "works" from meeting 12.

Shared control (scenarios sweep / sweep_slope: every robot asks for one speed, 0 to 20 km/h): the figure shows,
against the speed the rider asks for, the reached speed, the rider's authority (1 = the chair does exactly what the
rider asks), how often the chair holds back, falls, torque near the limit, wheel-speed headroom and the largest tilt.
"Pass" does not apply there: the sweep asks for unsafe speeds on purpose. CSVs from before these columns existed
still work; the new panels and columns stay empty for them.
Autopilot + rider (task Twowheelbalance-Twb-Shared, scenarios shared / shared_nolean / shared_auto): make eval also
writes trace_<scenario>_<date>.csv (one row per step). It is plotted as trace_<scenario>_<date>.png next to it
(comparisons: <scenario>_trace.png): commanded vs reached speed and turning rate over time, with what the autopilot
wants, what the rider adds and the reference the two are fused into. "Followed" = how much of the rider's deviations
the chair actually did (1 = all of it, 0 = none), to compare with how much they were supposed to count.
Scenario "flat" was called "cruise" before: eval_cruise_*.csv and old CSVs without a scenario in the name count as "flat".
A run that has no CSV for the scenario (or a folder that does not exist) is left out with a WARNING instead of stopping
the plot; every run keeps its colour, so the same label has the same colour in every figure of a comparison.
Needs only numpy and matplotlib (no Isaac Sim), so it also runs on a laptop.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    sys.exit("plot_eval.py needs matplotlib:  python -m pip install matplotlib")

COLORS = ["#0f7889", "#d66e1e", "#5e54aa", "#28824b", "#b9322d"]   # teal, orange, purple, green, red (as in the notes)
TAU_MAX = 144.0                                                     # wheel torque limit [N.m]
_NAME = re.compile(r"^eval_(.*?)_?(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.csv$")


ALIASES = {"cruise": "flat"}        # old scenario names -> current ones (make eval EVAL_SCENARIO=cruise became flat)


def canonical(scenario: str | None) -> str | None:
    """Current name of a scenario: 'cruise' -> 'flat', everything else unchanged."""
    return ALIASES.get(scenario, scenario) if scenario else scenario


def scenario_of(path: str) -> str:
    """eval_slope_2026-12-04_10-00-00.csv -> 'slope'; eval_cruise_... and old eval_2026-....csv -> 'flat'."""
    m = _NAME.match(os.path.basename(path))
    return canonical(m.group(1) or "flat") if m else "?"


def find_csvs(folder: str, scenario: str | None) -> list[str]:
    found = [c for c in glob.glob(os.path.join(folder, "**", "eval_*.csv"), recursive=True) if "_compare" not in c]
    return [c for c in found if scenario is None or scenario_of(c) == canonical(scenario)]


_COLOR_BY_LABEL: dict[str, str] = {}   # comparisons: one fixed colour per run label (set in main / all_scenarios)


def color_of(i: int, label: str) -> str:
    """Colour of a run: fixed per label in a comparison (a run missing from one scenario does not shift the others),
    otherwise by position."""
    return _COLOR_BY_LABEL.get(label, COLORS[i % len(COLORS)])


def fix_colors(labels: list[str]) -> None:
    _COLOR_BY_LABEL.clear()
    _COLOR_BY_LABEL.update({lab: COLORS[i % len(COLORS)] for i, lab in enumerate(labels)})


def load(path: str) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    data = np.atleast_1d(data)
    cols = {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}
    if "samples" in cols:                       # same rule as the table printed by make eval: < 0.5 s of samples = not measured
        keep = cols["samples"] > 30
        cols = {k: v[keep] for k, v in cols.items()}
    return cols


def mass_groups(mass: np.ndarray, width: float = 20.0) -> list[tuple[float, float, np.ndarray]]:
    edges = np.arange(0.0, max(mass.max(), 1.0) + width, width)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mass >= lo) & (mass < hi)
        if m.any():
            out.append((lo, hi, m))
    return out


MAX_WZ_ERR = 0.3     # rad/s, set from --max-turn-error


def passed(d: dict[str, np.ndarray], max_err: float) -> np.ndarray:
    ok = (d["falls"] == 0) & (d["abs_err"] < max_err)
    if "wz_abs_err" in d:
        ok &= d["wz_abs_err"] < MAX_WZ_ERR
    return ok


SWEEP_BIN = 0.5      # m/s, width of the asked-speed bins in the sweep figure
FALL_DEG = 34.4      # bad_orientation termination: 0.6 rad


def is_sweep(scenario: str) -> bool:
    return scenario.startswith("sweep")


def with_asked(runs: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    """Adds column 'asked' = the speed the rider asks for. That is wish_vx; in the Shared task the commanded speed
    (the reference) is something else, because it is limited to the task's top speed. Old CSVs: the command."""
    out = []
    for label, d in runs:
        wish = col(d, "wish_vx")
        out.append((label, {**d, "asked": wish if np.isfinite(wish).all() else d["cmd_vx"]}))
    return out


def col(d: dict, name: str) -> np.ndarray:
    """A column, or NaNs if the CSV was written before that column existed."""
    return d[name] if name in d else np.full(len(d["vx"]), np.nan)


def nanmean(v) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def nanpct(v, q) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanpercentile(v, q)) if np.isfinite(v).any() else float("nan")


def binned_median(ax, x, y, color, width=10.0):
    """Median of y in mass bins, drawn as a line over the scatter."""
    edges = np.arange(0.0, x.max() + width, width)
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() >= 3:
            cx.append((lo + hi) / 2)
            cy.append(np.median(y[m]))
    if cx:
        ax.plot(cx, cy, color=color, lw=2.0)


def plot(runs: list[tuple[str, dict]], out_png: str, max_err: float, trained_from: float | None, scenario: str):
    has_com = any("com_x_cm" in d and np.nanstd(d["com_x_cm"]) > 1e-3 for _, d in runs)
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.8), constrained_layout=True)
    axes = axes.ravel()
    panels = [
        ("vx", "reached speed [m/s]"),
        ("abs_err", "speed error |cmd - v| [m/s]"),
        ("wz_abs_err", "turn-rate error |cmd - w_z| [rad/s]"),
        ("pitch_sd_deg", "pitch oscillation (std) [deg]"),
        ("abs_torque", "mean |wheel torque| [N.m] *"),
        ("flips_per_s", "torque reversals [1/s] *"),
    ]
    for k, (col, title) in enumerate(panels):
        ax = axes[k]
        for i, (label, d) in enumerate(runs):
            if col not in d:
                continue
            c = color_of(i, label)
            ax.scatter(d["rider_kg"], d[col], s=9, alpha=0.45, color=c, label=label)
            binned_median(ax, d["rider_kg"], d[col], c)
        if col == "vx":
            cmds = [d["cmd_vx"].mean() for _, d in runs if "cmd_vx" in d]
            if cmds:
                ax.axhline(cmds[0], color="0.4", ls="--", lw=1)
                ax.text(ax.get_xlim()[1], cmds[0], f"command {cmds[0]:g} m/s ", ha="right", va="bottom", fontsize=8, color="0.4", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        if col == "abs_err":
            ax.axhline(max_err, color="#b9322d", ls="--", lw=1)
            ax.text(ax.get_xlim()[1], max_err, f"pass limit {max_err:g} m/s ", ha="right", va="bottom", fontsize=8, color="#b9322d", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        if col == "wz_abs_err":
            if max((np.max(d[col]) for _, d in runs if col in d), default=0.0) > 0.5 * MAX_WZ_ERR:
                ax.axhline(MAX_WZ_ERR, color="#b9322d", ls="--", lw=1)
                ax.text(ax.get_xlim()[1], MAX_WZ_ERR, f"pass limit {MAX_WZ_ERR:g} rad/s ", ha="right", va="bottom", fontsize=8, color="#b9322d", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        if col == "abs_torque" and max(np.max(d[col]) for _, d in runs if col in d) > 0.5 * TAU_MAX:
            ax.axhline(TAU_MAX, color="0.4", ls="--", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0 if col != "vx" else None)
    # falls per rider-mass group
    ax = axes[6]
    width = 16.0 / max(len(runs), 1)
    for i, (label, d) in enumerate(runs):
        groups = mass_groups(d["rider_kg"])
        x = np.array([(lo + hi) / 2 for lo, hi, _ in groups]) + (i - (len(runs) - 1) / 2) * width
        share = np.array([100.0 * (d["falls"][m] > 0).mean() for _, _, m in groups])
        ax.bar(x, share, width=width, color=color_of(i, label), alpha=0.8, label=label)
    ax.set_title("robots that fell [%] per 20 kg group", fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_xlim(-5, 125)
    if all((d["falls"] == 0).all() for _, d in runs):
        ax.text(60, 50, "no robot fell", ha="center", va="center", fontsize=12, color="#28824b")
    # CoM offset vs speed error (only if it varied)
    if has_com:
        ax = axes[7]
        for i, (label, d) in enumerate(runs):
            if "com_x_cm" in d:
                ax.scatter(d["com_x_cm"], d["abs_err"], s=9, alpha=0.45, color=color_of(i, label), label=label)
        ax.set_title("speed error vs CoM offset", fontsize=10)
        ax.set_xlabel("CoM offset forward [cm]")
    else:
        axes[7].axis("off")
    for k, ax in enumerate(axes[:7]):
        ax.set_xlabel("rider mass [kg]")
        ax.grid(alpha=0.25)
        if trained_from is not None and trained_from > 0:
            ax.axvspan(0, trained_from, color="0.9", zorder=0)
    if trained_from:
        axes[0].text(trained_from / 2, axes[0].get_ylim()[0], "not trained", ha="center", va="bottom", fontsize=8, color="0.45")
    if len(runs) > 1:
        axes[0].legend(fontsize=8, markerscale=2)
    rates = ", ".join(f"{label}: {100 * passed(d, max_err).mean():.0f} % pass" for label, d in runs)
    fig.suptitle(f"make eval, scenario {scenario}: {rates}   (pass = no fall, speed error < {max_err:g} m/s, "
                 f"turn-rate error < {MAX_WZ_ERR:g} rad/s)", fontsize=11)
    fig.text(0.995, 0.003, "* velocity drive: Isaac Lab's estimate of the torque, not the solver's value; "
             "torque drive (PID): exact", ha="right", va="bottom", fontsize=7.5, color="0.4")
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def summary(runs: list[tuple[str, dict]], max_err: float, scenario: str) -> str:
    L = [f"# make eval summary, scenario {scenario}", "",
         f"pass = no fall, mean speed error < {max_err:g} m/s and mean turn-rate error < {MAX_WZ_ERR:g} rad/s", "",
         "torque columns: for the velocity drive these are Isaac Lab's estimate, not the solver's torque", ""]
    for label, d in runs:
        wz = d.get("wz_abs_err", np.zeros_like(d["vx"]))
        L += [f"## {label}", "",
              "| rider mass | robots | speed [m/s] | speed error [m/s] | turn error [rad/s] | pitch std [deg] | |torque| [N.m] | reversals [1/s] | authority | max tilt [deg] | fell | pass |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        auth, tilt = col(d, "authority"), col(d, "max_tilt_deg")
        def row(name, m):
            return (f"| {name} | {int(m.sum())} | {d['vx'][m].mean():.2f} | {d['abs_err'][m].mean():.2f} | {wz[m].mean():.2f} | "
                    f"{d['pitch_sd_deg'][m].mean():.2f} | {d['abs_torque'][m].mean():.1f} | {d['flips_per_s'][m].mean():.1f} | "
                    f"{nanmean(auth[m]):.2f} | {nanpct(tilt[m], 100):.1f} | "
                    f"{100 * (d['falls'][m] > 0).mean():.0f} % | {100 * passed(d, max_err)[m].mean():.0f} % |")
        L.append(row("all", np.ones_like(d["vx"], dtype=bool)))
        for lo, hi, m in mass_groups(d["rider_kg"]):
            L.append(row(f"{lo:.0f}-{hi:.0f} kg", m))
        L.append("")
    return "\n".join(L)


def plot_sweep(runs: list[tuple[str, dict]], out_png: str, scenario: str):
    """Shared control: everything against the speed the rider asks for (one speed per robot)."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.8), constrained_layout=True)
    axes = axes.ravel()
    runs = with_asked(runs)
    vmax = max(float(np.nanmax(d["asked"])) for _, d in runs)

    def scatter(ax, y_of, title, x_key="asked", width=SWEEP_BIN):
        for i, (label, d) in enumerate(runs):
            y = y_of(d)
            ok = np.isfinite(y)
            if not ok.any():
                continue
            c = color_of(i, label)
            ax.scatter(d[x_key][ok], y[ok], s=9, alpha=0.45, color=c, label=label)
            binned_median(ax, d[x_key][ok], y[ok], c, width=width)
        ax.set_title(title, fontsize=10)

    def note(ax, y, text, color="0.4"):
        lo, hi = ax.get_ylim()
        if y > hi:                         # keep the reference line (and its label) inside the panel
            ax.set_ylim(lo, y * 1.08)
        ax.axhline(y, color=color, ls="--", lw=1)
        ax.text(ax.get_xlim()[1], y, text + " ", ha="right", va="bottom", fontsize=8, color=color,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))

    ax = axes[0]
    scatter(ax, lambda d: d["vx"], "reached speed [m/s]")
    ax.plot([0, vmax], [0, vmax], color="0.4", ls="--", lw=1)
    ax.text(0.45 * vmax, 0.45 * vmax, "what the rider asks  ", ha="right", va="bottom", fontsize=8, color="0.4")
    note(ax, 5.55, "Genny top speed (20 km/h)", "#b9322d")
    scatter(axes[1], lambda d: col(d, "authority"), "rider's authority (1 = does what the rider asks)")
    axes[1].set_ylim(0, 1.05)
    # falls per asked-speed bin
    ax = axes[2]
    edges = np.arange(0.0, vmax + SWEEP_BIN, SWEEP_BIN)
    width = SWEEP_BIN * 0.8 / max(len(runs), 1)
    for i, (label, d) in enumerate(runs):
        xs, share = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (d["asked"] >= lo) & (d["asked"] < hi)
            if m.any():
                xs.append((lo + hi) / 2 + (i - (len(runs) - 1) / 2) * width)
                share.append(100.0 * (d["falls"][m] > 0).mean())
        ax.bar(xs, share, width=width, color=color_of(i, label), alpha=0.8, label=label)
    ax.set_title(f"robots that fell [%] per {SWEEP_BIN:g} m/s", fontsize=10)
    ax.set_ylim(0, 100)
    if all((d["falls"] == 0).all() for _, d in runs):
        ax.text(vmax / 2, 50, "no robot fell", ha="center", va="center", fontsize=12, color="#28824b")
    scatter(axes[3], lambda d: 100 * col(d, "slower_share"), "chair holds back: > 0.2 m/s slower than asked [% of time]")
    axes[3].set_ylim(-3, 103)
    scatter(axes[4], lambda d: 100 * col(d, "near_limit_share"), "torque above 90 % of the limit [% of time] *")
    axes[4].set_ylim(-3, 103)
    scatter(axes[5], lambda d: col(d, "wheel_speed_max"), "fastest wheel / wheel speed limit")
    axes[5].set_ylim(0, 1.1)
    note(axes[5], 1.0, "no speed left to catch a forward fall", "#b9322d")
    scatter(axes[6], lambda d: col(d, "max_tilt_deg"), "largest tilt [deg]")
    axes[6].set_ylim(bottom=0)
    note(axes[6], FALL_DEG, f"fall ({FALL_DEG:g} deg)", "#b9322d")
    scatter(axes[7], lambda d: col(d, "authority"), "rider's authority vs rider mass", x_key="rider_kg", width=10.0)
    axes[7].set_ylim(0, 1.05)
    for k, ax in enumerate(axes):
        ax.set_xlabel("rider mass [kg]" if k == 7 else "speed the rider asks for [m/s]")
        ax.grid(alpha=0.25)
    if len(runs) > 1:
        axes[0].legend(fontsize=8, markerscale=2, loc="upper left")
    parts = ", ".join(f"{label}: authority {nanmean(col(d, 'authority')):.2f}, fell {100 * (d['falls'] > 0).mean():.0f} %"
                      for label, d in runs)
    fig.suptitle(f"make eval, scenario {scenario}: every robot asks for one speed from 0 to {vmax:.2f} m/s   ({parts})",
                 fontsize=11)
    try:                                   # keep a strip at the bottom free for the footnote
        fig.get_layout_engine().set(rect=(0.0, 0.025, 1.0, 0.975))
    except Exception:
        pass
    fig.text(0.995, 0.003, "* velocity drive: Isaac Lab's estimate of the torque, not the solver's value; "
             "torque drive (PID, LQR): exact.  Lines: median per bin.", ha="right", va="bottom", fontsize=7.5, color="0.4")
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def summary_sweep(runs: list[tuple[str, dict]], scenario: str, width: float = 1.0) -> str:
    L = [f"# make eval summary, scenario {scenario}", "",
         "every robot asks for one speed (column 'asked'); authority 1 = the chair does exactly what the rider asks;",
         "held back = share of the time > 0.2 m/s slower than asked; near limit = share of the time the torque is above",
         "90 % of the limit (velocity drive: Isaac Lab's estimate); top wheel = fastest wheel / wheel speed limit", ""]
    for label, d in with_asked(runs):
        L += [f"## {label}", "",
              "| asked [m/s] | robots | reached [m/s] | authority | held back | faster | near limit | top wheel | max tilt [deg] | fell |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        def row(name, m):
            return (f"| {name} | {int(m.sum())} | {d['vx'][m].mean():.2f} | {nanmean(col(d, 'authority')[m]):.2f} | "
                    f"{100 * nanmean(col(d, 'slower_share')[m]):.0f} % | {100 * nanmean(col(d, 'faster_share')[m]):.0f} % | "
                    f"{100 * nanmean(col(d, 'near_limit_share')[m]):.0f} % | {nanpct(col(d, 'wheel_speed_max')[m], 100):.2f} | "
                    f"{nanpct(col(d, 'max_tilt_deg')[m], 100):.1f} | {100 * (d['falls'][m] > 0).mean():.0f} % |")
        L.append(row("all", np.ones_like(d["vx"], dtype=bool)))
        edges = np.arange(0.0, d["asked"].max() + width, width)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (d["asked"] >= lo) & (d["asked"] < hi)
            if m.any():
                L.append(row(f"{lo:.0f}-{hi:.0f}", m))
        L.append("")
    return "\n".join(L)


SCENARIO_ORDER = ["flat", "turn", "fast", "autopilot", "rider_moving", "rough", "slope", "sweep", "sweep_slope",
                  "shared", "shared_nolean", "shared_auto"]


# ----------------------------------------------------------------------------------------------------------------------
# Autopilot + rider: commanded vs reached over time (trace_*.csv of the task Twowheelbalance-Twb-Shared)
# ----------------------------------------------------------------------------------------------------------------------
def trace_of(eval_csv: str) -> str | None:
    """The trace that make eval wrote together with an eval CSV (same name, trace_ instead of eval_), if there is one."""
    name = os.path.basename(eval_csv)
    path = os.path.join(os.path.dirname(eval_csv), name.replace("eval_", "trace_", 1))
    return path if name.startswith("eval_") and os.path.isfile(path) else None


def load_trace(path: str) -> tuple[list[str], list[dict[str, np.ndarray]]]:
    """(track names, one dict of columns per track). Old traces without tracks: one unnamed track."""
    with open(path) as f:
        first = f.readline()
    names = first.split(":", 1)[1].strip().split("|") if first.startswith("# tracks:") else None
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=float, skip_header=1 if names else 0))
    cols = {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}
    if "track" not in cols:
        return [""], [cols]
    ids = cols["track"].astype(int)
    names = names or [f"track {k + 1}" for k in range(ids.max() + 1)]
    return names, [{c: v[ids == k] for c, v in cols.items()} for k in range(len(names))]


def followed(t: dict, k: str) -> float:
    """Share of the rider's deviations the chair did: least-squares slope of (reached - autopilot) on (rider's part)."""
    dev, got = t[f"{k}_rider"], t[k] - t[f"{k}_autopilot"]
    den = float(np.sum(dev**2))
    return float(np.sum(dev * got) / den) if den > 1e-2 else float("nan")


def trace_numbers(t: dict) -> dict:
    if len(t["t"]) == 0:
        return dict(a_v=np.nan, a_w=np.nan, err_v=np.nan, err_w=np.nan, follow_v=np.nan, follow_w=np.nan, robots=0, fell=0)
    return dict(a_v=float(t["authority_v"].mean()), a_w=float(t["authority_w"].mean()),
                err_v=float(np.abs(t["v_ref"] - t["v"]).mean()), err_w=float(np.abs(t["w_ref"] - t["w"]).mean()),
                follow_v=followed(t, "v"), follow_w=followed(t, "w"),
                robots=int(t["robots"][0]), fell=int(t["robots"][0] - t["robots"][-1]))


def _f(x: float) -> str:
    return "-" if not np.isfinite(x) else f"{x:.2f}"


def plot_trace(runs: list[tuple[str, tuple]], out_png: str, scenario: str):
    """One column per track, rows: forward speed and turning rate over time. Inputs and reference from the first run,
    reached per run."""
    names, ref_tracks = runs[0][1]
    n_tr = len(names)
    fig, axes = plt.subplots(2, n_tr, figsize=(4.6 * n_tr + 1.5, 7.6), sharex=True, sharey="row", constrained_layout=True,
                             squeeze=False)
    for j in range(n_tr):
        ref = ref_tracks[j]
        if len(ref["t"]) == 0:
            continue
        for row, (k, unit, name) in enumerate((("v", "m/s", "forward speed"), ("w", "rad/s", "turning rate"))):
            ax = axes[row, j]
            on = np.abs(ref[f"{k}_rider"]) > 0.02         # light bands where the rider adds something
            edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
            for a, b in zip(edges[::2], edges[1::2]):
                ax.axvspan(ref["t"][a], ref["t"][b - 1], color="#d66e1e", alpha=0.08, lw=0)
            ax.plot(ref["t"], ref[f"{k}_autopilot"], color="0.55", ls="--", lw=1.4, label="autopilot wants")
            ax.plot(ref["t"], ref[f"{k}_ref"], color="black", lw=1.4, label="reference (what the chair should do)")
            ax.plot(ref["t"], ref[f"{k}_autopilot"] + ref[f"{k}_rider"], color="#d66e1e", ls=":", lw=2.0,
                    label="autopilot + what the rider adds")
            for i, (label, (_, tracks)) in enumerate(runs):
                t, c = tracks[j], color_of(i, label)
                if len(t["t"]) == 0:
                    continue
                if len(runs) == 1:
                    ax.fill_between(t["t"], t[f"{k}_p10"], t[f"{k}_p90"], color=c, alpha=0.18, lw=0, label="80 % of the robots")
                ax.plot(t["t"], t[k], color=c, lw=2.0, label="reached (mean)" if len(runs) == 1 else f"reached, {label}")
            ax.axhline(0.0, color="0.8", lw=0.8, zorder=0)
            ax.grid(alpha=0.25)
            if j == 0:
                ax.set_ylabel(f"{name} [{unit}]")
        lines = []
        for label, (_, tracks) in runs:
            m = trace_numbers(tracks[j])
            lines.append(f"{label + ': ' if len(runs) > 1 else ''}followed {_f(m['follow_v'])} / {_f(m['follow_w'])}, "
                         f"error {_f(m['err_v'])} / {_f(m['err_w'])}, fell {m['fell']}/{m['robots']}")
        axes[0, j].set_title((names[j] or "") + "\n" + "\n".join(lines), fontsize=9.5)
        axes[1, j].set_xlabel("time since the start [s]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.045), frameon=False)
    m0 = trace_numbers(next((t for t in ref_tracks if len(t["t"])), ref_tracks[0]))
    fig.suptitle(f"make eval, scenario {scenario}: autopilot + rider, commanded vs reached   "
                 f"(lean counts {_f(m0['a_v'])}, handlebar counts {_f(m0['a_w'])})\n"
                 "per track: deviations followed speed / turning (1 = all of the rider's deviation was driven, 0 = none), "
                 "mean error to the reference [m/s] / [rad/s], robots fallen; shaded = the rider adds something",
                 fontsize=10.5)
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def summary_trace(runs: list[tuple[str, tuple]], scenario: str) -> str:
    L = ["", f"## autopilot + rider over time, scenario {scenario}", "",
         "followed = share of the rider's deviations from the autopilot that the chair did (1 = all, 0 = none, - = the "
         "rider adds nothing on this track); counts = how much they were supposed to count (authority). Means over the "
         "robots that did not fall.", "",
         "| run | track | lean counts | speed deviations followed | handlebar counts | turning deviations followed | "
         "error to reference [m/s] | [rad/s] | fell |", "|---|---|---|---|---|---|---|---|---|"]
    for label, (names, tracks) in runs:
        for name, t in zip(names, tracks):
            m = trace_numbers(t)
            L.append(f"| {label} | {name} | {_f(m['a_v'])} | {_f(m['follow_v'])} | {_f(m['a_w'])} | {_f(m['follow_w'])} | "
                     f"{_f(m['err_v'])} | {_f(m['err_w'])} | {m['fell']} of {m['robots']} |")
    return "\n".join(L)


def overview(table: dict, labels: list[str], scenarios: list[str], out_png: str, max_err: float):
    """Grouped bars: one group per scenario, one bar per run. table[scenario][label] = metrics dict."""
    panels = [("pass_rate", "robots that pass [%] (sweeps: does not apply)", 100), ("fell", "robots that fell at least once [%]", 100),
              ("err", "speed error [m/s] (bar: mean, line: 10-90 % of robots)", None),
              ("auth", "rider's authority (bar: mean, line: 10-90 %)", 1),
              ("pitch_sd", "pitch oscillation [deg] (bar: mean, line: 10-90 %)", None),
              ("tilt", "largest tilt per robot [deg] (bar: mean, line: 10-90 %)", None)]
    fig, axes = plt.subplots(2, 3, figsize=(20, 8), constrained_layout=True)
    x = np.arange(len(scenarios))
    width = 0.8 / max(len(labels), 1)
    for ax, (key, title, ymax) in zip(axes.ravel(), panels):
        for i, lab in enumerate(labels):
            xs, ys, lo, hi = [], [], [], []
            for j, sc in enumerate(scenarios):
                m = table.get(sc, {}).get(lab)
                if m is None or m.get(key) is None or not np.isfinite(m[key]):
                    continue
                xs.append(x[j] + (i - (len(labels) - 1) / 2) * width)
                ys.append(m[key])
                lo.append(m.get(key + "_p10", m[key])); hi.append(m.get(key + "_p90", m[key]))
            c = color_of(i, lab)
            ax.bar(xs, ys, width=width * 0.92, color=c, label=lab)
            if key in ("err", "pitch_sd", "auth", "tilt"):
                ax.vlines(xs, lo, hi, color="0.25", lw=1.2)
            if key == "pass_rate":
                for xx, yy in zip(xs, ys):     # several runs: numbers upright would run into each other
                    ax.text(xx, yy + 1.5, f"{yy:.0f}", ha="center", va="bottom", fontsize=7.5, color="0.25",
                            rotation=90 if len(labels) > 2 else 0)
        if key == "err":
            ax.axhline(max_err, color="#b9322d", ls="--", lw=1)
            ax.text(x[0] - 0.45, max_err, f" pass limit {max_err:g} m/s", ha="left", va="bottom", fontsize=8, color="#b9322d",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        ax.set_xticks(x, [s.replace("_", "\n") for s in scenarios], fontsize=8.5)     # two lines: no overlap
        ax.set_xlim(-0.5, len(scenarios) - 0.5)
        ax.set_title(title, fontsize=10)
        if ymax:
            ax.set_ylim(0, ymax * 1.08)
        else:
            ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 1].legend(fontsize=9, frameon=False, loc="upper left")
    for j, sc in enumerate(scenarios):
        if is_sweep(sc):
            axes[0, 0].text(x[j], 4, "n/a", ha="center", va="bottom", fontsize=8, color="0.45")
    fig.suptitle(f"make eval, all scenarios: {', '.join(labels)}   (pass = no fall, speed error < {max_err:g} m/s, "
                 f"turn-rate error < {MAX_WZ_ERR:g} rad/s; missing bar = scenario not run)", fontsize=11)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def run_metrics(d: dict, max_err: float, scenario: str = "") -> dict:
    p10 = lambda v: float(np.percentile(v, 10)); p90 = lambda v: float(np.percentile(v, 90))
    auth, tilt = col(d, "authority"), col(d, "max_tilt_deg")
    return dict(n=len(d["vx"]), pass_rate=None if is_sweep(scenario) else 100 * passed(d, max_err).mean(),
                fell=100 * (d["falls"] > 0).mean(),
                auth=nanmean(auth), auth_p10=nanpct(auth, 10), auth_p90=nanpct(auth, 90),
                tilt=nanmean(tilt), tilt_p10=nanpct(tilt, 10), tilt_p90=nanpct(tilt, 90),
                err=float(d["abs_err"].mean()), err_p10=p10(d["abs_err"]), err_p90=p90(d["abs_err"]),
                werr=float(d.get("wz_abs_err", np.zeros(1)).mean()),
                pitch_sd=float(d["pitch_sd_deg"].mean()), pitch_sd_p10=p10(d["pitch_sd_deg"]), pitch_sd_p90=p90(d["pitch_sd_deg"]),
                flips=float(d["flips_per_s"].mean()))


def all_scenarios(folders: list[str], labels: list[str], out_dir: str, max_err: float, trained_from):
    fix_colors(labels)                  # same colour per run in every figure, also where a run is missing
    found = {lab: {} for lab in labels}
    for lab, f in zip(labels, folders):
        if not os.path.isdir(f):
            print(f"WARNING: {f} is not a run folder, {lab} is left out")
            continue
        for c in find_csvs(f, None):
            sc = scenario_of(c)
            if sc not in found[lab] or os.path.getmtime(c) > os.path.getmtime(found[lab][sc]):
                found[lab][sc] = c
    scen = {sc for v in found.values() for sc in v}
    scenarios = [s for s in SCENARIO_ORDER if s in scen] + sorted(scen - set(SCENARIO_ORDER))
    if not scenarios:
        sys.exit("no eval_*.csv in the given folders")
    for lab in labels:
        missing = [sc for sc in scenarios if sc not in found[lab]]
        if missing and found[lab]:
            print(f"WARNING: {lab} has no CSV for {', '.join(missing)} (left empty in those figures)")
        elif not found[lab]:
            print(f"WARNING: {lab} has no eval_*.csv at all")
    os.makedirs(out_dir, exist_ok=True)
    table, parts = {}, []
    for sc in scenarios:
        runs = [(lab, load(found[lab][sc])) for lab in labels if sc in found[lab]]
        if is_sweep(sc):
            plot_sweep(runs, os.path.join(out_dir, f"{sc}.png"), sc)
            text = summary_sweep(runs, sc)
        else:
            plot(runs, os.path.join(out_dir, f"{sc}.png"), max_err, trained_from, sc)
            text = summary(runs, max_err, sc)
        traces = [(lab, trace_of(found[lab][sc])) for lab in labels if sc in found[lab]]
        if traces and all(t for _, t in traces):
            tr = [(lab, load_trace(t)) for lab, t in traces]
            plot_trace(tr, os.path.join(out_dir, f"{sc}_trace.png"), sc)
            text += "\n" + summary_trace(tr, sc)
        parts.append(text.replace("# make eval summary", "## make eval summary", 1))
        table[sc] = {}
        for lab, d in runs:
            table[sc][lab] = run_metrics(d, max_err, sc)
    overview(table, labels, scenarios, os.path.join(out_dir, "overview.png"), max_err)
    L = [f"# make eval comparison: {', '.join(labels)}", "",
         f"pass = no fall, mean speed error < {max_err:g} m/s and mean turn-rate error < {MAX_WZ_ERR:g} rad/s", "",
         "| scenario | run | robots | pass | fell | speed error [m/s] | turn error [rad/s] | authority | pitch std [deg] | max tilt [deg] | reversals [1/s] * |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sc in scenarios:
        for lab in labels:
            m = table[sc].get(lab)
            if m is None:
                L.append(f"| {sc} | {lab} | not run | | | | | | | | |")
                continue
            pass_txt = "n/a" if m["pass_rate"] is None else f"{m['pass_rate']:.0f} %"
            L.append(f"| {sc} | {lab} | {m['n']} | {pass_txt} | {m['fell']:.0f} % | {m['err']:.3f} | {m['werr']:.3f} | "
                     f"{m['auth']:.2f} | {m['pitch_sd']:.2f} | {m['tilt']:.1f} | {m['flips']:.1f} |")
    L += ["", "\\* velocity drive: from Isaac Lab's torque estimate, not comparable with the torque-driven PID / LQR", "",
          "CSVs used:", ""] + [f"- {lab} / {sc}: `{found[lab][sc]}`" for lab in labels for sc in scenarios if sc in found[lab]]
    L += ["", "# Per scenario", ""] + parts
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:len(scenarios) * len(labels) + 5]))
    print(f"\nwritten to {out_dir}/: overview.png, {', '.join(s + '.png' for s in scenarios)}, summary.md")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", name).strip("-") or "runs"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="*", help="eval_*.csv files or run folders (folder = its newest eval_*.csv); several = comparison")
    p.add_argument("--latest", metavar="DIR",
                   help="use the newest eval_*.csv below DIR (e.g. logs/rsl_rl) or in the current folder")
    p.add_argument("--labels", nargs="*", help="one label per CSV / folder (default: the run folder name)")
    p.add_argument("--scenario", default=None,
                   help="only use CSVs of this scenario (flat [old name: cruise], rough, slope, turn, rider_moving, fast, autopilot, sweep, "
                        "sweep_slope, shared, shared_nolean, shared_auto) for folders/--latest")
    p.add_argument("--all-scenarios", action="store_true",
                   help="run folders only: every scenario found -> one figure each + overview.png + summary.md")
    p.add_argument("--compare-dir", default="comparison",
                   help="comparisons of several runs go to <compare-dir>/<labels>/ (a single CSV is plotted next to itself)")
    p.add_argument("--max-speed-error", type=float, default=0.2, help="pass limit for the mean speed error [m/s]")
    p.add_argument("--max-turn-error", type=float, default=0.3, help="pass limit for the mean turn-rate error [rad/s]")
    p.add_argument("--trained-from", type=float, default=None,
                   help="lightest rider mass seen in training [kg]; lighter riders are shaded (rider task: 40)")
    a = p.parse_args()
    global MAX_WZ_ERR
    MAX_WZ_ERR = a.max_turn_error
    if a.labels and len(a.labels) != len(a.csv) + (1 if a.latest else 0):
        p.error(f"{len(a.labels)} labels for {len(a.csv) + (1 if a.latest else 0)} runs")
    default_labels = lambda paths: [os.path.basename(os.path.normpath(f)) if os.path.isdir(f)
                                    else os.path.basename(os.path.dirname(os.path.abspath(f))) or f for f in paths]
    if a.all_scenarios:
        labels = a.labels or default_labels(a.csv)
        out_dir = os.path.join(a.compare_dir, _safe("_".join(labels)))
        all_scenarios(a.csv, labels, out_dir, a.max_speed_error, a.trained_from)
        return
    a.scenario = canonical(a.scenario)
    what = f"eval_{a.scenario}_*.csv" if a.scenario else "eval_*.csv"
    if a.scenario == "flat":
        what += " (or the old eval_cruise_*.csv)"
    asked = len(a.csv) + (1 if a.latest else 0)          # runs asked for (some may be left out below)
    if a.labels:
        fix_colors(a.labels)
    pairs = []                                           # (label or None, csv) of the runs that have the scenario
    for k, f in enumerate(a.csv):
        lab = a.labels[k] if a.labels else None
        if os.path.isdir(f):        # a run folder: take its newest eval CSV (of the scenario)
            found = find_csvs(f, a.scenario)
            if not found:
                print(f"WARNING: no {what} in {f}, {lab or 'this run'} is left out "
                      f"(make eval EVAL_SCENARIO=... CHECKPOINT=... from that folder adds it)")
                continue
            pairs.append((lab, max(found, key=os.path.getmtime)))
        elif os.path.isfile(f):
            pairs.append((lab, f))
        else:
            print(f"WARNING: {f} does not exist, {lab or 'this run'} is left out")
    if a.latest:
        here = [c for c in glob.glob("eval_*.csv")          # CSV written into the current folder (no log_dir)
                if "_compare" not in c and (a.scenario is None or scenario_of(c) == a.scenario)]
        found = find_csvs(a.latest, a.scenario) + here
        if found:
            pairs.append((a.labels[-1] if a.labels else None, max(found, key=os.path.getmtime)))
        else:
            print(f"WARNING: no {what} below {a.latest}")
    if not asked:
        p.error("give at least one CSV or --latest DIR")
    if not pairs:
        sys.exit(f"no {what} in any of the given runs, nothing to plot")
    files = [f for _, f in pairs]
    labels = [lab or default for (lab, _), default in zip(pairs, default_labels(files))]
    scenarios = sorted({scenario_of(f) for f in files})
    if len(scenarios) > 1:
        print(f"WARNING: comparing different scenarios {scenarios}; use --scenario (make eval_plot EVAL_SCENARIO=...)")
    scenario = "+".join(scenarios)
    runs = [(lab, load(f)) for lab, f in zip(labels, files)]
    if asked > 1:                   # a comparison stays one, also when runs were left out
        out_dir = os.path.join(a.compare_dir, _safe("_".join(a.labels or labels)))
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, scenario)
    else:
        base = os.path.splitext(files[0])[0]
    if is_sweep(scenario):
        plot_sweep(runs, base + ".png", scenario)
        text = summary_sweep(runs, scenario)
    else:
        plot(runs, base + ".png", a.max_speed_error, a.trained_from, scenario)
        text = summary(runs, a.max_speed_error, scenario)
    traces = [trace_of(f) for f in files]
    trace_png = None
    if all(traces):                         # Twb-Shared: commanded vs reached over time
        tr = [(lab, load_trace(t)) for lab, t in zip(labels, traces)]
        trace_png = os.path.splitext(traces[0])[0] + ".png" if asked == 1 else base + "_trace.png"
        plot_trace(tr, trace_png, scenario)
        text += "\n" + summary_trace(tr, scenario)
    with open(base + ".md", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nplots: {base}.png" + (f", {trace_png}" if trace_png else "") + f"\ntable: {base}.md")


if __name__ == "__main__":
    main()
