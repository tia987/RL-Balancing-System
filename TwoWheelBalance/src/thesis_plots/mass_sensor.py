"""Section 4.3: what the student loses without the rider's mass. Reached minus asked speed against the rider's mass.

Data: teacher and student, eval_flat_*.csv (the speed is read from the lean). Dots = robots, line = median per 10 kg.
"""
from common import INK, MASS, STYLE, WIDTH, available, groups, handle, note, np, plt, save


def draw():
    data = available(("teacher", "student"), "flat")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(WIDTH, 2.35), layout="constrained")
    note("Average error velocity [m/s] by rider mass, median (reached speed)")
    ax.axhline(0, color=INK, lw=0.8)
    for r, d in data.items():
        c, mk, ls = STYLE[r]
        dv = d["vx"] - d["cmd_vx"]
        ax.scatter(d["rider_kg"], dv, s=5, color=c, alpha=0.22, lw=0)
        bins = [(lo + 5, (d["rider_kg"] >= lo) & (d["rider_kg"] <= lo + 10)) for lo in range(MASS[0], MASS[-1], 10)]
        line = [(x, np.median(dv[m])) for x, m in bins if m.sum() >= 3]
        if line:
            ax.plot(*zip(*line), color=c, marker=mk, ls=ls, ms=4, mec="white", mew=0.5)
        note(f"- flat, {r}: " + ", ".join(f"{g} kg {np.median(dv[m]):+.2f} ({np.median(d['vx'][m]):.2f})"
                                          for g, m in groups(d["rider_kg"]) if m.any()))
    ax.set_title("Average error velocity [m/s]")
    ax.set_xlabel("Rider mass [kg]")
    ax.set_xticks(MASS)
    names = {"teacher": "teacher", "student": "student"}
    fig.legend(handles=[handle(r, n) for r, n in names.items() if r in data], loc="outside upper left",
               ncol=2, handlelength=2.6)
    save(fig, "results/fig_mass_sensor.pdf")


if __name__ == "__main__":
    draw()