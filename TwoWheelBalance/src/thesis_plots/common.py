"""Shared by all scripts of this folder: paths, look of the figures, reading the CSVs, drawing helpers.

Every script draws ONE figure (or table) of the report and can be run alone:   python robustness.py
It reads the evaluations directly from the training logs, <repository>/logs/rsl_rl/twb (RUNS below says which run is
which; another place: THESIS_LOGS=/path/to/twb python robustness.py), and the robot's own files, and writes
    figures/setup/... or figures/results/...   the figure, same folders as images/ in the LaTeX project
    figures/numbers/<script>.md                every number behind it, and the files it was drawn from
Needs only numpy and matplotlib, no Isaac Sim.
"""
from __future__ import annotations

import glob
import hashlib
import logging
import os
import re

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)      # harmless messages about the maths font
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(HERE, "figures")
PACKAGE = os.path.join(HERE, "..", "TwoWheelBalance")          # the Isaac Lab package next to this folder
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LOGS = os.path.expanduser(os.environ.get("THESIS_LOGS", os.path.join(REPO, "logs", "rsl_rl", "twb")))

RUNS = {                        # name in the report -> run folder in LOGS
    "student": "week_14/6_curriculum_distill_gru_vmax=4.0",
    "teacher": "week_14/5_curriculum_vmax=4.0",          # the one this student was distilled from: keep them a pair
    "teacher_2_5ms": "week_13/5_shared_v2+fall_penalty", # only for speed_range.py
    "teacher_4ms": "week_14/2_vmax=4.0",                 # only for speed_range.py
    "PID": "week_15/PID",
    "LQR": "week_12/7_LQR",
}

# ------------------------------------------------------------------------------------------------ look
WIDTH = 5.0                     # in, \textwidth of the RSL template: include the PDFs without scaling them
INK, MUTED, GRID, LEAN = "#1a1a1a", "#666666", "#dddddd", "#f3e3b8"
STYLE = {                       # colour (checked for colour blindness), marker, line style: the same in every figure
    "student": ("#1f6fd1", "o", "-"),
    "teacher": ("#7b2d8e", "s", (0, (5, 1.5))),
    "LQR": ("#00a085", "^", (0, (3, 1, 1, 1))),
    "PID": ("#e8641b", "D", (0, (1.2, 1))),
    "teacher_4ms": ("#e0567a", "v", (0, (1.2, 1))),
    "teacher_2_5ms": ("#8a7a00", "P", (0, (3, 1, 1, 1))),
}
CONTROLLERS = ("student", "teacher", "LQR", "PID")
MASS = (40, 60, 80, 100, 120)   # rider-mass groups [kg]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "cm", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.6, "pdf.fonttype": 42,
    "axes.titlelocation": "left",
})

# ------------------------------------------------------------------------------------------------ output
MISSING: set[str] = set()       # files that a figure would need and that are not there (listed by make_all.py)
SOURCES: list[tuple[str, str, str]] = []        # (figure, file, SHA-256) of everything drawn so far
_NOTES: list[str] = []
_USED: list[str] = []


def note(text: str):
    """One line for figures/numbers/<script>.md."""
    _NOTES.append(text)


def used(path: str) -> str:
    """Remember that the current figure is drawn from this file; returns the path."""
    if path not in _USED:
        _USED.append(path)
    return path


def in_repo(path: str) -> str:
    """Path as seen from the repository, with / on every system."""
    return os.path.relpath(path, REPO).replace(os.sep, "/")


def _write_notes(name: str):
    """figures/numbers/<script>.md: the noted numbers, then the files with their checksums."""
    stem = os.path.splitext(os.path.basename(name))[0]
    files = []
    for path in _USED:
        with open(path, "rb") as f:
            files.append((stem, in_repo(path), hashlib.sha256(f.read()).hexdigest()))
    if _NOTES or files:
        os.makedirs(os.path.join(FIGURES, "numbers"), exist_ok=True)
        lines = _NOTES + ([""] if _NOTES else []) + (["Drawn from (SHA-256):"] if files else [])
        with open(os.path.join(FIGURES, "numbers", stem + ".md"), "w") as f:
            f.write("\n".join(lines + [f"- {p}  {h}" for _, p, h in files]) + "\n")
    SOURCES.extend(files)
    _NOTES.clear()
    _USED.clear()


def save(fig, name: str, **kw):
    """figures/<name>, plus the noted numbers. No bbox_inches='tight': it would change the width."""
    path = os.path.join(FIGURES, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None}, **kw)     # no date: same data = same file
    plt.close(fig)
    _write_notes(name)
    print("wrote", os.path.relpath(path, HERE))


def save_text(text: str, name: str):
    path = os.path.join(FIGURES, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    _write_notes(name)
    print("wrote", os.path.relpath(path, HERE))


# ------------------------------------------------------------------------------------------------ reading the logs
_NAME = re.compile(r"^(eval|trace)_(.*?)_?(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.csv$")


def newest(folder: str, scenario: str, kind: str = "eval") -> str | None:
    """Newest <kind>_<scenario>_<date>.csv of a folder, None if there is none."""
    found = []
    for path in glob.glob(os.path.join(glob.escape(folder), f"{kind}_*.csv")):
        m = _NAME.match(os.path.basename(path))
        if m and m.group(1) == kind and m.group(2) == scenario:
            found.append((m.group(3), path))
    return max(found)[1] if found else None


def _csv(run: str, scenario: str, kind: str) -> str | None:
    path = newest(os.path.join(LOGS, RUNS[run]), scenario, kind)
    if path is None:
        MISSING.add(f"{RUNS[run]}/{kind}_{scenario}_<date>.csv")
        return None
    return used(path)


def table(run: str, scenario: str) -> dict[str, np.ndarray] | None:
    """make eval, one row per robot. Robots with less than 0.5 s of samples are left out."""
    path = _csv(run, scenario, "eval")
    if path is None:
        return None
    d = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True, dtype=float))
    d = d[d["samples"] > 30]
    return {k: d[k] for k in d.dtype.names}


def trace(run: str, scenario: str) -> dict[str, dict[str, np.ndarray]] | None:
    """make eval over time: {track name: columns}, means over the robots of the track that have not fallen."""
    path = _csv(run, scenario, "trace")
    if path is None:
        return None
    with open(path) as f:
        names = f.readline().split(":", 1)[1].strip().split("|")
    d = np.genfromtxt(path, delimiter=",", names=True, dtype=float, skip_header=1)
    return {n: {c: d[c][d["track"] == k] for c in d.dtype.names} for k, n in enumerate(names)}


def available(runs, scenario: str, load=table) -> dict:
    """{run: data} of the runs that have this scenario."""
    return {r: d for r in runs if (d := load(r, scenario)) is not None}


def groups(mass: np.ndarray):
    """(label, mask) of every rider-mass group."""
    for lo, hi in zip(MASS[:-1], MASS[1:]):
        yield f"{lo}\u2013{hi}", (mass >= lo) & ((mass < hi) if hi != MASS[-1] else (mass <= hi + 0.05))


GROUP_LABELS = [g for g, _ in groups(np.zeros(1))]

# ------------------------------------------------------------------------------------------------ autopilot tracks
TRACKS = (("slalom", "Rider leans while driving"), ("stop and go", "Rider leans during a stop"))


def shade_lean(ax, t):
    """Light band where the rider leans."""
    on = np.abs(t["v_rider"]) > 0.02
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(t["t"][a], t["t"][b - 1], color=LEAN, alpha=0.55, lw=0, zorder=0)


def followed(t) -> float:
    """Share of the rider's extra speed that the chair drove (least squares): 1 = all of it, 0 = none."""
    dev = t["v_rider"]
    den = np.sum(dev**2)
    return float(np.sum(dev * (t["v"] - t["v_autopilot"])) / den) if den > 1e-2 else np.nan


# ------------------------------------------------------------------------------------------------ drawing helpers
def handle(run: str, label: str | None = None, marker: bool = True):
    """Legend entry of a run."""
    c, m, ls = STYLE[run]
    return plt.Line2D([], [], color=c, ls=ls, marker=m if marker else None, ms=4, label=label or run)


def canvas(width: float, height: float):
    """Empty drawing area in inches, for the diagrams."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x: float, y: float, w: float, h: float, text: str, main: bool = False, dashed: bool = False):
    """Rounded box with centred text; (x, y) is its centre."""
    ax.add_patch(matplotlib.patches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.04", lw=0.9, ls="--" if dashed else "-",
        fc="#e4edf9" if main else "white", ec=STYLE["student"][0] if main else INK))
    ax.text(x, y, text, ha="center", va="center", fontsize=8, linespacing=1.25)


def arrow(ax, points, text: str = "", at=None, ha: str = "center", va: str = "bottom"):
    """Arrow along the given corner points, with an optional label at `at`."""
    points = np.asarray(points, dtype=float)
    ax.plot(*points.T, color=INK, lw=0.9, solid_capstyle="butt", solid_joinstyle="miter")
    ax.annotate("", points[-1], points[-1] - 0.02 * (points[-1] - points[-2]) / np.linalg.norm(points[-1] - points[-2]),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=8, shrinkA=0, shrinkB=0))
    if text:
        ax.text(*at, text, ha=ha, va=va, fontsize=7.5, linespacing=1.2)
