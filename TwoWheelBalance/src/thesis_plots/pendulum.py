"""Section 2.2: planar model, the wheels on one axle and chair + rider as one rigid body. A drawing, no data."""
from common import INK, MUTED, STYLE, arrow, canvas, np, plt, save


def draw():
    fig, ax = canvas(3.2, 2.35)
    blue, r, axle = STYLE["student"][0], 0.42, np.array([1.25, 0.82])
    ground, phi = axle[1] - r, np.radians(20)
    com = axle + 1.25 * np.array([np.sin(phi), np.cos(phi)])
    ax.plot([0.15, 2.9], [ground] * 2, color=MUTED, lw=0.9)
    for x in np.arange(0.2, 2.9, 0.16):
        ax.plot([x, x - 0.07], [ground, ground - 0.07], color=MUTED, lw=0.5)
    ax.add_patch(plt.Circle(axle, r, fc="#f1f1f1", ec=INK, lw=1.2))
    ax.plot([axle[0]] * 2, [axle[1], axle[1] + 1.42], color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.plot(*np.array([axle, com]).T, color=blue, lw=2.2)
    ax.add_patch(plt.Circle(com, 0.11, fc="#c9dcf5", ec=blue, lw=1.4, zorder=3))
    ax.plot(*com, "o", color=blue, ms=2.5, zorder=4)
    ax.plot(*axle, "o", color=INK, ms=3.5, zorder=4)
    # angle, torque, weight, lengths
    a = np.linspace(0, phi, 20)
    arrow(ax, axle + 1.02 * np.column_stack([np.sin(a), np.cos(a)]))
    ax.text(axle[0] + 0.16, axle[1] + 1.09, r"$\varphi$", ha="center", va="bottom", fontsize=9.5)
    a = np.linspace(np.radians(-25), np.radians(50), 30)
    arrow(ax, axle + 0.54 * np.column_stack([np.sin(a), np.cos(a)]))
    ax.text(axle[0] - 0.30, axle[1] + 0.54, r"$\tau$", ha="center", va="center", fontsize=9.5)
    arrow(ax, [com, com - [0, 0.38]])
    ax.text(com[0] + 0.05, com[1] - 0.33, r"$Mg$", ha="left", va="center", fontsize=9)
    ax.text(com[0] + 0.19, com[1] + 0.02, "centre of mass of\nchair + rider: $M,\\ I_G$", ha="left", va="center", fontsize=8)
    ax.text(*(axle + 0.56 * (com - axle) + [0.07, -0.05]), r"$l$", ha="left", va="center", fontsize=9.5)
    ax.annotate("", (axle[0], ground), axle, arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8, shrinkA=2, shrinkB=0))
    ax.text(axle[0] - 0.05, axle[1] - r / 2, r"$r$", ha="right", va="center", fontsize=9)
    ax.text(axle[0] - r - 0.1, axle[1], "wheels:\n$m_w,\\ I_w$", ha="right", va="center", fontsize=8)
    arrow(ax, [[axle[0], ground - 0.2], [axle[0] + 0.62, ground - 0.2]])
    ax.text(axle[0] + 0.68, ground - 0.2, r"$x,\ v=\dot x$", ha="left", va="center", fontsize=9)
    save(fig, "setup/pendulum.pdf")


if __name__ == "__main__":
    draw()
