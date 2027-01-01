"""Section 4.1: do teacher and student stay upright? Largest tilt of every chair during the test, against the rider's mass.

Data: teacher and student, eval_flat_*.csv, eval_rough_*.csv and eval_slope_*.csv (column max_tilt_deg; make eval, 256
robots, 1 m/s, 18 s). Dots = robots, line = median per 10 kg. Above FALL the chair counts as fallen.
"""
from common import MASS, STYLE, WIDTH, available, handle, note, np, plt, save

GROUNDS = (("flat", "Flat"), ("rough", "Rough"), ("slope", "Slopes"))
FALL = np.degrees(0.6)          # deg, limit of the termination bad_orientation in env_cfg.py


def draw():
    data = {s: available(("teacher", "student"), s) for s, _ in GROUNDS}
    if not any(data.values()):
        return
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), sharex=True, sharey=True, layout="constrained")
    note("Largest tilt of a robot [deg]: median, largest of all robots; robots that fell")
    for ax, (s, title) in zip(axes, GROUNDS):
        ax.axhline(FALL, color="#b3261e", lw=1.0, ls=(0, (4, 2)))
        for r, d in data[s].items():
            c, mk, ls = STYLE[r]
            m, tilt = d["rider_kg"], d["max_tilt_deg"]
            ax.scatter(m, tilt, s=5, color=c, alpha=0.22, lw=0)
            bins = [(lo + 5, (m >= lo) & (m <= lo + 10)) for lo in range(MASS[0], MASS[-1], 10)]
            line = [(x, np.median(tilt[k])) for x, k in bins if k.sum() >= 3]
            if line:
                ax.plot(*zip(*line), color=c, marker=mk, ls=ls, ms=3.5, mec="white", mew=0.5)
            note(f"- {s}, {r}: {np.median(tilt):.1f}, {tilt.max():.1f}; {int(np.sum(d['falls'] > 0))} of {len(m)}")
        ax.set_title(title)
        ax.set_xticks(MASS[::2])
    axes[0].text(MASS[0], FALL - 1.2, "fall", color="#b3261e", va="top", ha="left")
    axes[0].set_ylim(0, 38)
    axes[0].set_ylabel("Largest tilt [deg]")
    axes[1].set_xlabel("Rider mass [kg]")
    fig.legend(handles=[handle(r) for r in ("teacher", "student") if any(r in d for d in data.values())],
               loc="outside upper left", ncol=2, handlelength=2.6)
    save(fig, "results/fig_balance.pdf")


if __name__ == "__main__":
    draw()
