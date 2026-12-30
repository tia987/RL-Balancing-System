"""Section 4.2: autopilot only, the rider's lean is a disturbance. Speed and chair pitch over time on two tracks.

Data: trace_shared_auto_*.csv of student, PID and LQR (mean of the 64 robots per track that have not fallen). The pitch row
appears as soon as the traces have the pitch column (make eval since 29 Dec 2026).
"""
from common import INK, LEAN, MUTED, STYLE, TRACKS, WIDTH, available, followed, handle, note, np, plt, save, shade_lean, trace

AUTOPILOT = dict(color=INK, lw=1.1)
WISH = dict(color=MUTED, lw=1.1, ls=(0, (1.2, 1.2)))


def draw():
    runs = available(("PID", "LQR", "student"), "shared_auto", trace)
    if not runs:
        return
    pitch = {r: d for r, d in runs.items() if "pitch" in d["slalom"]}
    n = 2 if pitch else 1
    fig, axes = plt.subplots(n, 2, figsize=(WIDTH, 2.25 if n == 1 else 3.3), sharex=True, sharey="row", squeeze=False,
                             layout="constrained", gridspec_kw=dict(height_ratios=[1.5, 1][:n]))
    note("Autopilot only, over time")
    for j, (track, title) in enumerate(TRACKS):
        ref = next(iter(runs.values()))[track]
        for ax in axes[:, j]:
            shade_lean(ax, ref)
        axes[0, j].plot(ref["t"], ref["v_autopilot"], **AUTOPILOT, zorder=2)
        axes[0, j].plot(ref["t"], ref["v_autopilot"] + ref["v_rider"], **WISH, zorder=2)
        for r, d in runs.items():
            t = d[track]
            axes[0, j].plot(t["t"], t["v"], color=STYLE[r][0], ls=STYLE[r][2], zorder=3)
            if r in pitch:
                axes[1, j].plot(t["t"], t["pitch"], color=STYLE[r][0], ls=STYLE[r][2])
            note(f"- {track}, {r}: mean speed error {np.mean(np.abs(t['v'] - t['v_autopilot'])):.2f} m/s, share of the rider's "
                 f"extra speed that was driven {followed(t):.2f}"
                 + (f", pitch {t['pitch'].min():.1f} to {t['pitch'].max():.1f} deg" if r in pitch else "")
                 + f", fell {int(t['robots'][0] - t['robots'][-1])} of {int(t['robots'][0])}")
        axes[0, j].set_title(title)
        axes[-1, j].set_xlabel("Time [s]")
        axes[-1, j].set_xlim(0, 18)
    axes[0, 0].set_ylabel("Speed [m/s]")
    if n == 2:
        axes[1, 0].set_ylabel("Chair pitch [deg]")
    h = [
        plt.Line2D([], [], label="autopilot (target)", **AUTOPILOT),
        plt.Line2D([], [], label="autopilot + lean", **WISH),
    ] + [handle(r, marker=False) for r in runs]
    # h += [plt.Rectangle((0, 0), 1, 1, color=LEAN, alpha=0.7, lw=0, label="rider leans")]
    fig.legend(handles=h, loc="outside upper left", ncol=3, handlelength=2.0, columnspacing=1.2)
    save(fig, "results/fig_autopilot_track.pdf")


if __name__ == "__main__":
    draw()