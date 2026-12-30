"""Section 2.3: who tells the chair what to do, and what the policy receives. A drawing, no data."""
from common import arrow, box, canvas, save


def draw():
    fig, ax = canvas(5.0, 1.95)
    box(ax, 0.50, 1.25, 0.80, 0.34, "Autopilot")
    box(ax, 0.50, 0.65, 0.80, 0.34, "Rider")
    box(ax, 2.55, 0.95, 0.90, 0.95, "Policy", main=True)
    box(ax, 4.45, 0.95, 0.85, 0.50, "Chair\n+ rider")
    arrow(ax, [[0.90, 1.25], [2.10, 1.25]], r"$v_\mathrm{auto},\ \omega_\mathrm{auto}$", (1.50, 1.29))
    arrow(ax, [[0.90, 0.65], [2.10, 0.65]], r"lean $\lambda$, handlebar $\omega_\mathrm{h}$", (1.50, 0.69))
    arrow(ax, [[3.00, 0.95], [4.02, 0.95]], "wheel speed\ntargets", (3.51, 0.99))
    arrow(ax, [[2.55, 1.62], [2.55, 1.43]], r"switch $a_v,\ a_\omega$: does the rider count?", (2.55, 1.66))
    arrow(ax, [[4.45, 0.70], [4.45, 0.26], [2.55, 0.26], [2.55, 0.47]], "IMU, speed, wheel speeds", (3.50, 0.22), va="top")
    save(fig, "setup/signals.pdf")


if __name__ == "__main__":
    draw()
