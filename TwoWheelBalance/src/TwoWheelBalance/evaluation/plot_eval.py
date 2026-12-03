"""Plots and a pass/fail summary from the CSV that `make eval` writes (eval_<scenario>_<date>.csv, one row per robot).

    python TwoWheelBalance/src/TwoWheelBalance/evaluation/plot_eval.py <eval.csv> [<eval2.csv> ...]
    python TwoWheelBalance/src/TwoWheelBalance/evaluation/plot_eval.py --latest logs/rsl_rl/twb
    python .../plot_eval.py run1/eval_a.csv pid/eval_b.csv --labels RL PID     (compare: same axes, one colour each)
    python .../plot_eval.py logs/rsl_rl/twb/<rl run> logs/rsl_rl/twb/<pid run>  (a folder = its newest eval_*.csv)
    python .../plot_eval.py <rl run> <pid run> --scenario slope                 (only CSVs of that scenario)

Writes next to the (first) CSV:
    <name>.png   panels against rider mass: reached speed, speed error, turn-rate error, pitch oscillation, torque,
                 torque reversals, falls (+ CoM offset vs speed error if the CoM was randomised)
    <name>.md    table per rider-mass group and the pass rate

A robot PASSES when it did not fall, its mean speed error is below --max-speed-error (default 0.2 m/s) and its mean
turn-rate error below --max-turn-error (default 0.3 rad/s), the definition of "works" from meeting 12.
Old CSVs without a scenario in the name count as scenario "cruise".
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


def scenario_of(path: str) -> str:
    """eval_slope_2026-12-04_10-00-00.csv -> 'slope'; old eval_2026-....csv -> 'cruise'."""
    m = _NAME.match(os.path.basename(path))
    return (m.group(1) or "cruise") if m else "?"


def find_csvs(folder: str, scenario: str | None) -> list[str]:
    found = [c for c in glob.glob(os.path.join(folder, "**", "eval_*.csv"), recursive=True) if "_compare" not in c]
    return [c for c in found if scenario is None or scenario_of(c) == scenario]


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
            c = COLORS[i % len(COLORS)]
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
        ax.bar(x, share, width=width, color=COLORS[i % len(COLORS)], alpha=0.8, label=label)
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
                ax.scatter(d["com_x_cm"], d["abs_err"], s=9, alpha=0.45, color=COLORS[i % len(COLORS)], label=label)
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
              "| rider mass | robots | speed [m/s] | speed error [m/s] | turn error [rad/s] | pitch std [deg] | |torque| [N.m] | reversals [1/s] | fell | pass |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        def row(name, m):
            return (f"| {name} | {int(m.sum())} | {d['vx'][m].mean():.2f} | {d['abs_err'][m].mean():.2f} | {wz[m].mean():.2f} | "
                    f"{d['pitch_sd_deg'][m].mean():.2f} | {d['abs_torque'][m].mean():.1f} | {d['flips_per_s'][m].mean():.1f} | "
                    f"{100 * (d['falls'][m] > 0).mean():.0f} % | {100 * passed(d, max_err)[m].mean():.0f} % |")
        L.append(row("all", np.ones_like(d["vx"], dtype=bool)))
        for lo, hi, m in mass_groups(d["rider_kg"]):
            L.append(row(f"{lo:.0f}-{hi:.0f} kg", m))
        L.append("")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="*", help="eval_*.csv files or run folders (folder = its newest eval_*.csv); several = comparison")
    p.add_argument("--latest", metavar="DIR",
                   help="use the newest eval_*.csv below DIR (e.g. logs/rsl_rl) or in the current folder")
    p.add_argument("--labels", nargs="*", help="one label per CSV (default: the run folder name)")
    p.add_argument("--scenario", default=None,
                   help="only use CSVs of this scenario (cruise, rough, slope, turn, rider_moving, fast) for folders/--latest")
    p.add_argument("--max-speed-error", type=float, default=0.2, help="pass limit for the mean speed error [m/s]")
    p.add_argument("--max-turn-error", type=float, default=0.3, help="pass limit for the mean turn-rate error [rad/s]")
    p.add_argument("--trained-from", type=float, default=None,
                   help="lightest rider mass seen in training [kg]; lighter riders are shaded (rider task: 40)")
    a = p.parse_args()
    global MAX_WZ_ERR
    MAX_WZ_ERR = a.max_turn_error
    what = f"eval_{a.scenario}_*.csv" if a.scenario else "eval_*.csv"
    files = []
    for f in a.csv:
        if os.path.isdir(f):        # a run folder: take its newest eval CSV (of the scenario)
            found = find_csvs(f, a.scenario)
            if not found:
                sys.exit(f"no {what} in {f} (run make eval with CHECKPOINT=... from that folder first)")
            files.append(max(found, key=os.path.getmtime))
        else:
            files.append(f)
    if a.latest:
        here = [c for c in glob.glob("eval_*.csv")          # CSV written into the current folder (no log_dir)
                if "_compare" not in c and (a.scenario is None or scenario_of(c) == a.scenario)]
        found = find_csvs(a.latest, a.scenario) + here
        if not found:
            sys.exit(f"no {what} below {a.latest}")
        files.append(max(found, key=os.path.getmtime))
    if not files:
        p.error("give at least one CSV or --latest DIR")
    scenarios = sorted({scenario_of(f) for f in files})
    if len(scenarios) > 1:
        print(f"WARNING: comparing different scenarios {scenarios}; use --scenario (make eval_plot EVAL_SCENARIO=...)")
    scenario = "+".join(scenarios)
    labels = a.labels or [os.path.basename(os.path.dirname(os.path.abspath(f))) or f for f in files]
    runs = [(lab, load(f)) for lab, f in zip(labels, files)]
    base = os.path.splitext(files[0])[0] + ("_compare" if len(files) > 1 else "")
    plot(runs, base + ".png", a.max_speed_error, a.trained_from, scenario)
    text = summary(runs, a.max_speed_error, scenario)
    with open(base + ".md", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nplots: {base}.png\ntable: {base}.md")


if __name__ == "__main__":
    main()

