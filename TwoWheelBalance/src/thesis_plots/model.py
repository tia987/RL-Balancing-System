"""Section 2.2: what the rider's mass changes. Left: how fast a tilt grows. Right: how far in front of the axle the same
lean puts the centre of mass.

Data: the planar model of the LQR (../TwoWheelBalance/tasks/twb/mdp/lqr_design.py) with the numbers of the robot's URDF.
"""
import importlib.util
import math

from common import INK, MASS, PACKAGE, WIDTH, note, np, os, plt, save, used


def lqr_model():
    """lqr_design.py loaded by path (importing the package would start Isaac Lab), and the chair with a rider."""
    spec = importlib.util.spec_from_file_location("lqr_design", used(os.path.join(PACKAGE, "tasks/twb/mdp/lqr_design.py")))
    lqr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lqr)
    return lqr, lqr.ChairModel(used(os.path.join(PACKAGE, "assets/data/tw_balance_rider.urdf")),
                               {"rider": 0.536, "rider_legs": 0.464})


def lean_for(v: float) -> float:
    """Lean [rad] with which the rider asks for v [m/s]: env_cfg_rider.py, lean_max, speed_full, lean_shape."""
    return 0.35 * math.sqrt(v / 5.55)


def draw():
    lqr, chair = lqr_model()
    mass = np.arange(MASS[0], MASS[-1] + 1, 5.0)
    pole = np.array([np.linalg.eigvals(lqr.balance_model(chair.params(m))[0]).real.max() for m in mass])
    double = 1000 * np.log(2) / pole
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.1), layout="constrained")
    ax.plot(mass, double, color=INK)
    ax.set_ylim(0, 160)
    ax.set_title("Time in which a tilt doubles [ms]")
    note("Unstable pole of the planar model: " + ", ".join(f"{m:.0f} kg {p:.2f} 1/s (a tilt doubles in {d:.0f} ms)"
                                                           for m, p, d in zip(mass, pole, double) if m % 20 == 0))
    for v, grey in ((2.0, "#1a1a1a"), (1.0, "#6b6b6b"), (0.5, "#a3a3a3")):
        angle = [math.degrees(chair.params(m, lean_for(v))["alpha"]) for m in mass]
        bx.plot(mass, angle, color=grey)
        bx.text(mass[-1] + 2, angle[-1], f"{v:g} m/s", va="center", fontsize=7.5)
        note(f"Balance angle when the rider leans {math.degrees(lean_for(v)):.1f} deg (asks for {v:g} m/s): "
             + ", ".join(f"{m:.0f} kg {x:.2f} deg" for m, x in zip(mass, angle) if m % 20 == 0))
    bx.set_ylim(0, None)
    bx.set_xlim(40, 138)
    bx.set_title("Balance angle from the rider's lean [deg]")
    for a in (ax, bx):
        a.set_xticks(MASS)
        a.set_xlabel("Rider mass [kg]")
    save(fig, "setup/model.pdf")


if __name__ == "__main__":
    draw()
