"""Section 3.3: teacher and student, who sees what. A drawing, no data."""
from common import arrow, box, canvas, save


def draw():
    fig, ax = canvas(5.0, 1.45)
    box(ax, 0.85, 1.10, 1.50, 0.42, "rider mass,\nbalance pitch", dashed=True)
    box(ax, 0.85, 0.35, 1.50, 0.42, "what the chair\nmeasures")
    box(ax, 2.90, 1.10, 1.05, 0.42, "Teacher (PPO)")
    box(ax, 2.90, 0.35, 1.05, 0.42, "Student", main=True)
    box(ax, 4.40, 0.725, 1.10, 0.42, "imitate: mean\nsquared error")
    arrow(ax, [[1.60, 1.16], [2.375, 1.16]])
    arrow(ax, [[1.60, 0.35], [2.375, 0.35]])
    arrow(ax, [[1.98, 0.35], [1.98, 1.02], [2.375, 1.02]])
    arrow(ax, [[3.425, 1.10], [4.40, 1.10], [4.40, 0.935]], "action", (3.90, 1.13))
    arrow(ax, [[3.425, 0.35], [4.40, 0.35], [4.40, 0.515]], "action", (3.90, 0.31), va="top")
    save(fig, "setup/distillation.pdf")


if __name__ == "__main__":
    draw()
