"""Section 4.2: autopilot only, speed error against the rider's mass. Every controller gets the same command here.

Data: eval_shared_auto_*.csv of every controller (excluding teacher). Step line + marker = median of each 20 kg bin,
shaded band = middle half (25 % to 75 %) of the robots in that mass bin.
"""
from common import CONTROLLERS, STYLE, WIDTH, available, handle, note, np, plt, save

EDGES = np.array([40, 60, 80, 100, 120])
CENTERS = 0.5 * (EDGES[:-1] + EDGES[1:])
BIN_LABELS = [f"{a}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:])]


def draw():
    runs = available([c for c in CONTROLLERS if c.lower() not in ("teacher", "pid")], "shared_auto")
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
    note("Autopilot only, speed error [m/s] by rider mass: median (25 %, 75 %)")
    for r, d in runs.items():
        q = []
        for a, b in zip(EDGES[:-1], EDGES[1:]):
            m = (d["rider_kg"] >= a) & (d["rider_kg"] <= b if b == EDGES[-1] else d["rider_kg"] < b)
            q.append(np.percentile(d["abs_err"][m], (25, 50, 75)) if m.any() else [np.nan] * 3)
        q = np.array(q)
        q_step = np.vstack([q, q[-1:]])
        c, mk, ls = STYLE[r]
        ax.fill_between(EDGES, q_step[:, 0], q_step[:, 2], step="post", color=c, alpha=0.16, lw=0, zorder=2)
        ax.step(EDGES, q_step[:, 1], where="post", color=c, ls=ls, zorder=3)
        ax.plot(CENTERS, q[:, 1], color=c, marker=mk, ls="none", ms=4.5, mec="white", mew=0.6, zorder=4)
        note(f"- {r} ({d['rider_kg'].min():.0f}-{d['rider_kg'].max():.0f} kg): "
             + ", ".join(f"{g} kg {a[1]:.2f} ({a[0]:.2f}, {a[2]:.2f})" for g, a in zip(BIN_LABELS, q))
             + f"; fell {100 * np.mean(d['falls'] > 0):.1f} %; pitch oscillation (std) {np.mean(d['pitch_sd_deg']):.1f} deg")
    ax.set_xticks(EDGES)
    ax.set_xlim(EDGES[0], EDGES[-1])
    ax.grid(axis="x", visible=True, alpha=0.3)
    ax.set_ylim(0, None)
    ax.set_xlabel("Rider mass [kg]")
    ax.set_ylabel("Speed error [m/s]")
    fig.legend(handles=[handle(r) for r in runs], loc="outside upper left", ncol=len(runs), handlelength=2.6)
    save(fig, "results/fig_autopilot_error.pdf")


if __name__ == "__main__":
    draw()