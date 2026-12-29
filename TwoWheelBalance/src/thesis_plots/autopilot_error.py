"""Section 4.2: autopilot only, speed error against the rider's mass. Every controller gets the same command here.

Data: eval_shared_auto_*.csv of every controller (excluding teacher). Marker = median, bar = middle half of the robots of the mass group.
"""
from common import CONTROLLERS, GROUP_LABELS, STYLE, WIDTH, available, groups, handle, note, np, plt, save


def draw():
    runs = available([c for c in CONTROLLERS if c != "teacher"], "shared_auto")
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained")
    note("Autopilot only, speed error [m/s] by rider mass: median (25 %, 75 %)")
    for i, (r, d) in enumerate(runs.items()):
        q = np.array([np.percentile(d["abs_err"][m], (25, 50, 75)) if m.any() else [np.nan] * 3 for _, m in groups(d["rider_kg"])])
        x = np.arange(len(q)) + (i - (len(runs) - 1) / 2) * 0.13
        c, mk, ls = STYLE[r]
        ax.vlines(x, q[:, 0], q[:, 2], color=c, lw=1.2, alpha=0.6)
        ax.plot(x, q[:, 1], color=c, marker=mk, ls=ls, ms=4.5, mec="white", mew=0.6)
        note(f"- {r}: " + ", ".join(f"{g} kg {a[1]:.2f} ({a[0]:.2f}, {a[2]:.2f})" for g, a in zip(GROUP_LABELS, q))
             + f"; fell {100 * np.mean(d['falls'] > 0):.1f} %; pitch oscillation (std) {np.mean(d['pitch_sd_deg']):.1f} deg")
    ax.set_xticks(range(len(GROUP_LABELS)), GROUP_LABELS)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, None)
    ax.set_xlabel("Rider mass [kg]")
    ax.set_ylabel("Speed error [m/s]")
    fig.legend(handles=[handle(r) for r in runs], loc="outside upper left", ncol=len(runs), handlelength=2.6)
    save(fig, "results/fig_autopilot_error.pdf")


if __name__ == "__main__":
    draw()