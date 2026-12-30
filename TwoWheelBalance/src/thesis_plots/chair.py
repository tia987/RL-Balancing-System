"""Section 2.1: side view of the simulated chair and rider, to scale.

Data: the robot itself, ../TwoWheelBalance/assets/data/tw_balance_rider.urdf and its meshes (the ones Isaac Sim loads).
Blue = the part of the rider that leans on the hip joint, beige = the part that is fixed on the seat.
"""
import xml.etree.ElementTree as ET

from common import INK, MUTED, PACKAGE, WIDTH, np, os, plt, save, used

ASSETS = os.path.join(PACKAGE, "assets", "data")
UPPER = (0.55, 0.70, 0.88)


def load_obj(path: str) -> np.ndarray:
    """Triangles (n, 3, 3) of a Wavefront file."""
    v, f = [], []
    with open(used(path)) as file:
        for line in file:
            p = line.split()
            if p[:1] == ["v"]:
                v.append([float(x) for x in p[1:4]])
            elif p[:1] == ["f"]:
                i = [int(x.split("/")[0]) - 1 for x in p[1:]]
                f += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    return np.array(v)[np.array(f)]


def triangles():
    """All triangles of the robot in the frame of the chair, with their colours."""
    root = ET.parse(used(os.path.join(ASSETS, "tw_balance_rider.urdf"))).getroot()
    colours = {m.get("name"): [float(x) for x in m.find("color").get("rgba").split()[:3]] for m in root.findall("material")}
    offset = {j.find("child").get("link"): np.array([float(x) for x in j.find("origin").get("xyz").split()]) for j in root.findall("joint")}
    tri, col = [], []
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            t = load_obj(os.path.join(ASSETS, visual.find("geometry/mesh").get("filename"))) + offset.get(link.get("name"), 0.0)
            c = UPPER if link.get("name") == "rider" else colours[visual.find("material").get("name")]
            tri.append(t)
            col.append(np.tile(c, (len(t), 1)))
    return np.concatenate(tri), np.concatenate(col), offset


def draw():
    tri, col, offset = triangles()
    floor = offset["left_wheel"][2] - 0.3
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n[n[:, 1] > 0] *= -1                                          # seen from the rider's right side (-y)
    light = np.array([0.35, -0.75, 0.56])
    shade = 0.62 + 0.38 * np.clip(n @ light, 0, 1)
    order = np.argsort(-tri[:, :, 1].mean(axis=1))                 # far triangles first
    xz = tri[:, :, [0, 2]] - [0, floor]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.72))
    fig.subplots_adjust(0, 0, 1, 1)
    rgb = np.clip(col * shade[:, None], 0, 1)[order]
    ax.add_collection(plt.matplotlib.collections.PolyCollection(xz[order], facecolors=rgb, edgecolors=rgb, linewidths=0.25, rasterized=True))
    ax.plot([-0.98, 1.05], [0, 0], color=MUTED, lw=0.9)
    top, seat = xz[:, :, 1].max(), 0.64
    hip = offset["rider"][[0, 2]] - [0, floor]

    def height(x, z, text):
        ax.annotate("", (x, z), (x, 0), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
        ax.plot([x - 0.03, -0.24], [z, z], color=MUTED, lw=0.5, ls=(0, (4, 3)))
        ax.text(x - 0.02, z / 2, text, rotation=90, ha="right", va="center")

    height(-0.80, top, f"{top:.2f} m")
    height(-0.56, seat, f"seat {seat:.2f} m")
    ax.plot(*hip, "o", ms=6, mfc="white", mec="#b9322d", mew=1.4, zorder=5)
    ax.annotate("hip joint", hip, (0.40, 1.02), ha="left", va="center", color="#b9322d",
                arrowprops=dict(arrowstyle="-", color="#b9322d", lw=0.8, shrinkB=3))
    ax.text(0.33, 1.42, "head, trunk, arms:\nlean, 53.6 % of the rider", ha="left", va="center")
    ax.text(0.62, 0.47, "pelvis, legs:\nfixed, 46.4 %", ha="left", va="center")
    axle = offset["left_wheel"][[0, 2]] - [0, floor]
    ax.annotate("", axle, axle - [0, 0.3], arrowprops=dict(arrowstyle="<->", color="white", lw=0.9, shrinkA=0, shrinkB=0), zorder=6)
    ax.text(axle[0] + 0.02, axle[1] - 0.17, "0.30 m", color="white", ha="left", va="center", fontsize=7.5, zorder=6)
    ax.set_xlim(-0.98, 1.16)
    ax.set_ylim(-0.03, top + 0.03)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "setup/chair.pdf", dpi=400)


if __name__ == "__main__":
    draw()
