"""Section 4.2: the student on the same tracks with the same rider, the lean counted as a command (1) or ignored (0).

Data: trace_shared_*.csv (a = 1, 1) and trace_shared_auto_*.csv (a = 0, 0) of the student.
"""
from common import INK, MUTED, STYLE, TRACKS, WIDTH, followed, note, plt, save, shade_lean, trace

COUNTS, IGNORED = dict(color=STYLE["student"][0]), dict(color="#e0567a", ls=(0, (5, 1.5)))
AUTOPILOT, WISH = dict(color=INK, lw=1.1), dict(color=MUTED, lw=1.1, ls=(0, (1.2, 1.2)))


def draw():
    on, off = trace("student", "shared"), trace("student", "shared_auto")
    if on is None or off is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), sharex=True, sharey=True, layout="constrained")
    note("Student, same rider: share of the rider's extra speed that was driven")
    for ax, (track, title) in zip(axes, TRACKS):
        a, b = on[track], off[track]
        shade_lean(ax, a)
        ax.plot(a["t"], a["v_autopilot"], **AUTOPILOT)
        ax.plot(a["t"], a["v_autopilot"] + a["v_rider"], **WISH)
        ax.plot(a["t"], a["v"], **COUNTS)
        # ax.plot(b["t"], b["v"], **IGNORED)
        ax.set_title(title)
        ax.set_xlabel("Time [s]")
        ax.set_xlim(0, 18)
        note(f"- {track}: lean counts {followed(a):.2f}, lean ignored {followed(b):.2f}")
    axes[0].set_ylabel("Speed [m/s]")
    labels = (("autopilot", AUTOPILOT), ("autopilot + lean (target)", WISH), ("driven, lean counts", COUNTS)) #("driven, lean ignored", IGNORED))
    fig.legend(handles=[plt.Line2D([], [], label=n, **s) for n, s in labels], loc="outside upper left", ncol=4, handlelength=2.0,
               columnspacing=1.2)
    save(fig, "results/fig_authority.pdf")


if __name__ == "__main__":
    draw()
