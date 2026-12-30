"""Section 4.3: what the student loses without the rider's mass. Reached minus asked speed against the rider's mass.

Data: teacher and student, eval_flat_*.csv (left: the speed is read from the lean) and eval_shared_auto_*.csv
(right: the autopilot gives it). Dots = robots, line = median per 10 kg.
"""
from common import MASS, INK, STYLE, WIDTH, available, groups, handle, note, np, plt, save

CASES = (("flat", "Speed read from the rider's lean"), ("shared_auto", "Speed given by the autopilot"))


def draw():
    data = {s: available(("teacher", "student"), s) for s, _ in CASES}
    if not any(data.values()):
        return
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), sharex=True, sharey=True, layout="constrained")
    note("Reached minus asked speed [m/s] by rider mass, median (reached speed)")
    for ax, (s, title) in zip(axes, CASES):
        ax.axhline(0, color=INK, lw=0.8)
        for r, d in data[s].items():
            c, mk, ls = STYLE[r]
            dv = d["vx"] - d["cmd_vx"]
            ax.scatter(d["rider_kg"], dv, s=5, color=c, alpha=0.22, lw=0)
            bins = [(lo + 5, (d["rider_kg"] >= lo) & (d["rider_kg"] <= lo + 10)) for lo in range(MASS[0], MASS[-1], 10)]
            line = [(x, np.median(dv[m])) for x, m in bins if m.sum() >= 3]
            ax.plot(*zip(*line), color=c, marker=mk, ls=ls, ms=4, mec="white", mew=0.5)
            note(f"- {s}, {r}: " + ", ".join(f"{g} kg {np.median(dv[m]):+.2f} ({np.median(d['vx'][m]):.2f})"
                                             for g, m in groups(d["rider_kg"]) if m.any()))
        ax.set_title(title)
        ax.set_xlabel("Rider mass [kg]")
        ax.set_xticks(MASS)
    axes[0].set_ylabel("Reached \u2212 asked speed [m/s]")
    names = {"teacher": "teacher (knows the mass)", "student": "student (does not)"}
    fig.legend(handles=[handle(r, n) for r, n in names.items() if any(r in d for d in data.values())], loc="outside upper left",
               ncol=2, handlelength=2.6)
    save(fig, "results/mass_sensor.pdf")


if __name__ == "__main__":
    draw()
