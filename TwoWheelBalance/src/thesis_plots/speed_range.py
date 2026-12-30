"""Section 4.3: reached speed and falls against the asked speed, for three trainings (without the student).

Data: eval_sweep_*.csv of the three teachers (RUNS in common.py: teacher, teacher_4ms, teacher_4ms_curriculum).
Median and share of the robots per 0.5 m/s of asked speed.
"""
from common import INK, STYLE, WIDTH, available, handle, note, np, plt, save

LABELS = {"teacher": "up to 2.5 m/s", "teacher_4ms": "up to 4 m/s", "teacher_4ms_curriculum": "up to 4 m/s, curriculum"}


def draw():
    runs = available(LABELS, "sweep")
    if len(runs) < 2:           # a comparison needs at least two trainings
        return
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, layout="constrained", gridspec_kw=dict(height_ratios=[2.2, 1]))
    note("Asked speed -> reached speed [m/s], robots that fell [%]")
    ax.plot([0, 5.5], [0, 5.5], color=INK, lw=0.9)
    ax.text(4.55, 4.75, "reached = asked", ha="right", va="bottom", fontsize=7.5)
    for r, d in runs.items():
        c, mk, ls = STYLE[r]
        rows = []
        for lo in np.arange(0, 5.5, 0.5):
            m = (d["wish_vx"] >= lo) & (d["wish_vx"] < lo + 0.5 + 1e-6)
            if m.sum() >= 3:
                rows.append((lo + 0.25, np.median(d["vx"][m]), 100 * np.mean(d["falls"][m] > 0)))
        x, v, f = zip(*rows)
        for a, y in ((ax, v), (bx, f)):
            a.plot(x, y, color=c, marker=mk, ls=ls, ms=4, mec="white", mew=0.5, clip_on=False)
        note(f"- trained {LABELS[r]}: " + ", ".join(f"{a:.2f} -> {b:.2f}, {g:.0f} %" for a, b, g in rows))
    ax.set_ylabel("Reached speed [m/s]")
    ax.set_ylim(0, 5.5)
    bx.set_ylabel("Fell [%]")
    bx.set_ylim(0, max(10, bx.get_ylim()[1]))
    bx.set_xlabel("Asked speed [m/s]")
    bx.set_xlim(0, 5.6)
    ax.legend(handles=[handle(r, LABELS[r]) for r in runs], loc="upper left", title="Trained", alignment="left", handlelength=2.6)
    save(fig, "results/speed_range.pdf")


if __name__ == "__main__":
    draw()
