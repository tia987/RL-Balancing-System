"""Section 4.2: autopilot only, the rider's lean is a disturbance. Speed over time on two tracks.

Data: trace_shared_auto_*.csv of student and LQR (mean of the 64 robots per track that have not fallen).
"""
from common import INK, LEAN, MUTED, STYLE, TRACKS, WIDTH, available, followed, handle, note, np, plt, save, shade_lean, trace

AUTOPILOT = dict(color=INK, lw=1.1)
WISH = dict(color=MUTED, lw=1.1, ls=(0, (1.2, 1.2)))


def draw():
    runs = available(("LQR", "student"), "shared_auto", trace)
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.25), sharex=True, sharey=True, layout="constrained")
    note("Autopilot only, over time")
    for ax, (track, title) in zip(axes, TRACKS):
        ref = next(iter(runs.values()))[track]
        shade_lean(ax, ref)
        ax.plot(ref["t"], ref["v_autopilot"], **AUTOPILOT, zorder=2)
        ax.plot(ref["t"], ref["v_autopilot"] + ref["v_rider"], **WISH, zorder=2)
        for r, d in runs.items():
            t = d[track]
            ax.plot(t["t"], t["v"], color=STYLE[r][0], ls=STYLE[r][2], zorder=3)
            note(f"- {track}, {r}: mean speed error {np.mean(np.abs(t['v'] - t['v_autopilot'])):.2f} m/s, share of the rider's "
                 f"extra speed that was driven {followed(t):.2f}, "
                 f"fell {int(t['robots'][0] - t['robots'][-1])} of {int(t['robots'][0])}")
        ax.set_title(title)
        ax.set_xlabel("Time [s]")
        ax.set_xlim(0, 18)
    axes[0].set_ylabel("Speed [m/s]")
    h = [
        plt.Line2D([], [], label="autopilot (target)", **AUTOPILOT),
        plt.Line2D([], [], label="autopilot + lean", **WISH),
    ] + [handle(r, marker=False) for r in runs]
    # h += [plt.Rectangle((0, 0), 1, 1, color=LEAN, alpha=0.7, lw=0, label="rider leans")]
    fig.legend(handles=h, loc="outside upper left", ncol=2, handlelength=2.0, columnspacing=1.2)
    save(fig, "results/fig_autopilot_track.pdf")


if __name__ == "__main__":
    draw()