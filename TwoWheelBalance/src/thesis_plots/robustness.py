"""Section 4.1: which controller falls, with which rider, on rough ground and on slopes.

Data: eval_rough_*.csv and eval_slope_*.csv of every controller (excluding teacher; make eval, 256 robots, 1 m/s, 18 s).
"""
from common import CONTROLLERS, GROUP_LABELS, INK, WIDTH, available, groups, matplotlib, note, np, plt, save

TERRAINS = (("rough", "Rough ground: robots that fell [\%]"), ("slope", "Slopes: robots that fell [\%]"))


def draw():
    controllers = [c for c in CONTROLLERS if c != "teacher"]
    data = {s: available(controllers, s) for s, _ in TERRAINS}
    rows = [c for c in controllers if any(c in d for d in data.values())]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.72 + 0.30 * len(rows)), sharey=True, layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("falls", ["#ffffff", "#f6b8a8", "#d8412f", "#7d1410"])
    cmap.set_bad("#eeeeee")
    note("Robots that fell [\%], by rider mass")
    for ax, (s, title) in zip(axes, TERRAINS):
        z = np.full((len(rows), len(GROUP_LABELS)), np.nan)
        for i, c in enumerate(rows):
            if c in data[s]:
                d = data[s][c]
                g = list(groups(d["rider_kg"]))
                z[i] = [100 * np.mean(d["falls"][m] > 0) if m.any() else np.nan for _, m in g]
                note(f"- {s}, {c}: " + ", ".join(f"{n} kg {v:.1f} (n={int(m.sum())})" for (n, m), v in zip(g, z[i]))
                     + f"; all {100 * np.mean(d['falls'] > 0):.1f}")
        ax.imshow(np.ma.masked_invalid(z), cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(z):
            ax.text(j, i, "\u2013" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 45 else INK, fontweight="bold" if v > 0 else "normal")
        ax.set_xticks(range(z.shape[1]), GROUP_LABELS)
        ax.set_yticks(range(len(rows)), [r[0].upper() + r[1:] for r in rows])
        ax.set_xticks(np.arange(-0.5, z.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(False, which="major")
        ax.grid(True, which="minor", color="#c8c8c8", lw=0.6)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title)
    fig.supxlabel("Rider mass [kg]", fontsize=8)
    save(fig, "results/fig_robustness.pdf")


if __name__ == "__main__":
    draw()