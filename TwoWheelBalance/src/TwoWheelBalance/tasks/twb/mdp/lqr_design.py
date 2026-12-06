"""LQR design for the balancing chair with a seated rider: mdp/lqr_design.py  (numpy only, no Isaac Lab imports)

mdp/lqr_action.py calls this once at start-up, evaluation/planar/ uses it offline: both get the same gains.

Model (planar, linearised around "centre of mass straight above the axle", no wheel slip):
  wheels   both together: mass m_w, spin inertia I_w, radius r
  body     everything above the axle (chair + rider legs + rider upper body at a fixed lean) as ONE rigid body:
           mass M, centre of mass at distance l from the axle, pitch inertia I_G about that centre of mass
  input    tau = sum of the two wheel torques
  states   s = [ z, v - v_ref, phi, phi_dot ]
             z        integral of the speed error (removes steady errors: CoM offsets, slopes, rolling resistance)
             v        forward speed of the axle
             phi      angle between vertical and the line axle -> centre of mass (0 = balanced), phi_dot its rate
  turning  J w_z_dot = tau_diff * track / (2 r)     states [ integral of yaw-rate error, yaw-rate error ]

Equations (Lagrange, linearised):  a11 x'' + a12 phi'' = tau / r ;   a12 x'' + a22 phi'' - M g l phi = -tau
  with a11 = M + m_w + I_w / r^2,  a12 = M l,  a22 = M l^2 + I_G.
The controller runs at the policy rate and holds the torque until the next step, so the model is discretised with a
zero-order hold and the gains come from the discrete-time Riccati equation (dlqr). Weights: Bryson's rule,
Q_ii = 1 / (largest acceptable value of state i)^2,  R = 1 / (largest acceptable torque)^2.
accel_feedforward(): lean and torque that a steady acceleration needs, so the controller does not lag behind a
speeding-up reference (and the integral does not wind up).

The physical numbers are read from the robot's URDF (ChairModel), with the rider mass split exactly like the
rider_mass event does it, so the model follows the asset if it changes.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

G = 9.81


# ---------------------------------------------------------------------------------------------------------- URDF
def _vec(s: str | None) -> np.ndarray:
    return np.array([float(v) for v in (s or "0 0 0").split()], dtype=np.float64)


def load_urdf(path: str) -> tuple[dict, dict]:
    """Links {name: mass, com (xyz in link frame), iyy, izz, radius (cylinder collision, wheels)} and
    joints {name: type, parent, child, xyz}. Only zero rpy is supported (true for the chair URDFs)."""
    root = ET.parse(path).getroot()
    links, joints = {}, {}
    for ln in root.findall("link"):
        inert = ln.find("inertial")
        if inert is None:
            continue
        o = inert.find("origin")
        if o is not None and np.any(np.abs(_vec(o.get("rpy"))) > 1e-9):
            raise ValueError(f"lqr_design: inertial rpy of link {ln.get('name')} is not zero")
        I = inert.find("inertia")
        radius = None
        for col in ln.findall("collision"):
            cyl = col.find("geometry/cylinder")
            if cyl is not None:
                radius = float(cyl.get("radius"))
        links[ln.get("name")] = dict(mass=float(inert.find("mass").get("value")),
                                     com=_vec(o.get("xyz") if o is not None else None),
                                     iyy=float(I.get("iyy")), izz=float(I.get("izz")), radius=radius)
    for j in root.findall("joint"):
        o = j.find("origin")
        if o is not None and np.any(np.abs(_vec(o.get("rpy"))) > 1e-9):
            raise ValueError(f"lqr_design: joint {j.get('name')} has a rotated origin, not supported")
        joints[j.get("name")] = dict(type=j.get("type"), parent=j.find("parent").get("link"),
                                     child=j.find("child").get("link"), xyz=_vec(o.get("xyz") if o is not None else None))
    return links, joints


class ChairModel:
    """Physical parameters of chair + rider read from the URDF, for any rider mass and lean.

    fractions: share of the rider mass added to each rider link ({"rider": 0.536, "rider_legs": 0.464}), exactly as
    the rider_mass event does it (link mass + fraction * rider mass, inertia scaled by the same ratio).
    """

    def __init__(self, urdf_path: str, fractions: dict[str, float] | None = None, hip_joint: str = "rider_joint",
                 base_link: str = "base_link"):
        self.links, self.joints = load_urdf(urdf_path)
        self.fractions = dict(fractions or {})
        self.hip_joint = hip_joint
        self.base = base_link
        wheel_joints = [j for j in self.joints.values() if j["type"] == "continuous" and self.links[j["child"]]["radius"]]
        if len(wheel_joints) != 2:
            raise ValueError(f"lqr_design: expected 2 wheels in {urdf_path}, found {len(wheel_joints)}")
        w = self.links[wheel_joints[0]["child"]]
        self.r = w["radius"]
        self.m_w = sum(self.links[j["child"]]["mass"] for j in wheel_joints)
        self.I_w = sum(self.links[j["child"]]["iyy"] for j in wheel_joints)
        self.Iz_w = sum(self.links[j["child"]]["izz"] for j in wheel_joints)
        self.track = abs(wheel_joints[0]["xyz"][1] - wheel_joints[1]["xyz"][1])
        self.z_axle = float(np.mean([j["xyz"][2] for j in wheel_joints]))     # axle height in the base frame
        self._wheels = {j["child"] for j in wheel_joints}

    def bodies(self, rider_mass: float, lean: float = 0.0) -> list[tuple[float, float, float, float, float]]:
        """(mass, x, z, iyy, izz) of every body above the axle; x forward / z up relative to the axle, chair upright."""
        out = []
        for name, ln in self.links.items():
            if name in self._wheels:
                continue
            frac = self.fractions.get(name, 0.0)
            m = ln["mass"] + frac * rider_mass
            scale = m / ln["mass"]
            c = ln["com"].copy()
            if name != self.base:
                j = next(j for j in self.joints.values() if j["child"] == name)
                if j["parent"] != self.base:
                    raise ValueError("lqr_design: only links attached directly to the base are supported")
                if j["type"] == "revolute" and self.joints.get(self.hip_joint) is j:
                    ca, sa = math.cos(lean), math.sin(lean)               # rotation about +y (+ = lean forward)
                    c = np.array([ca * c[0] + sa * c[2], c[1], -sa * c[0] + ca * c[2]])
                c = j["xyz"] + c
            out.append((m, c[0], c[2] - self.z_axle, ln["iyy"] * scale, ln["izz"] * scale))
        return out

    def params(self, rider_mass: float, lean: float = 0.0) -> dict:
        """Lumped body: M, l, alpha (= atan2(cx, cz): +forward), I_G, and the yaw inertia J."""
        b = np.array(self.bodies(rider_mass, lean))
        m, x, z, iyy, izz = b.T
        M = m.sum()
        cx, cz = (m * x).sum() / M, (m * z).sum() / M
        I_G = (iyy + m * ((x - cx) ** 2 + (z - cz) ** 2)).sum()
        J = (izz + m * x**2).sum() + self.Iz_w + self.m_w * (self.track / 2) ** 2 + self.I_w * (self.track / (2 * self.r)) ** 2
        return dict(M=M, cx=cx, cz=cz, l=math.hypot(cx, cz), alpha=math.atan2(cx, cz), I_G=I_G, J=J,
                    m_w=self.m_w, I_w=self.I_w, r=self.r, track=self.track)


# ------------------------------------------------------------------------------------------------- linear models
def balance_model(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Continuous model of s = [z, v, phi, phi_dot], input tau (sum of the wheel torques)."""
    M, l, I_G, r = p["M"], p["l"], p["I_G"], p["r"]
    a11 = M + p["m_w"] + p["I_w"] / r**2
    a12, a22 = M * l, M * l * l + I_G
    det = a11 * a22 - a12 * a12
    mgl = M * G * l
    A = np.zeros((4, 4))
    A[0, 1] = 1.0
    A[1, 2] = -a12 * mgl / det
    A[2, 3] = 1.0
    A[3, 2] = a11 * mgl / det
    B = np.array([[0.0], [(a22 / r + a12) / det], [0.0], [-(a11 + a12 / r) / det]])
    return A, B


def yaw_model(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Continuous model of [integral of yaw-rate error, yaw-rate error], input tau_diff = tau_right - tau_left."""
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [p["track"] / (2 * p["r"] * p["J"])]])
    return A, B


def expm(A: np.ndarray) -> np.ndarray:
    """Matrix exponential (scaling and squaring + Taylor series), enough for these small, well-scaled matrices."""
    norm = np.linalg.norm(A, 1)
    s = max(0, int(math.ceil(math.log2(norm))) + 1) if norm > 0.5 else 0
    X = A / (2.0**s)
    E, term = np.eye(A.shape[0]), np.eye(A.shape[0])
    for k in range(1, 20):
        term = term @ X / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def c2d(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order-hold discretisation."""
    n, m = B.shape
    Z = np.zeros((n + m, n + m))
    Z[:n, :n], Z[:n, n:] = A * dt, B * dt
    E = expm(Z)
    return E[:n, :n], E[:n, n:]


def dlqr(Ad: np.ndarray, Bd: np.ndarray, Q: np.ndarray, R: np.ndarray, iters: int = 200_000, tol: float = 1e-11):
    """Discrete LQR by iterating the Riccati equation. Returns K (u = -K s) and P."""
    P = Q.copy()
    for _ in range(iters):
        BtP = Bd.T @ P
        K = np.linalg.solve(R + BtP @ Bd, BtP @ Ad)
        Pn = Q + Ad.T @ P @ (Ad - Bd @ K)
        Pn = 0.5 * (Pn + Pn.T)
        if np.max(np.abs(Pn - P)) <= tol * max(1.0, np.max(np.abs(Pn))):
            P = Pn
            break
        P = Pn
    else:
        raise RuntimeError("lqr_design: Riccati iteration did not converge")
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K, P


def bryson(max_states, max_input) -> tuple[np.ndarray, np.ndarray]:
    return np.diag([1.0 / v**2 for v in max_states]), np.array([[1.0 / max_input**2]])


# --------------------------------------------------------------------------------------------------- gain tables
def gain_table(model: ChairModel, masses, dt: float, lean: float = 0.0,
               max_balance=(0.3, 0.2, 0.05, 0.5), max_tau: float = 100.0,
               max_yaw=(0.2, 0.15), max_tau_diff: float = 60.0) -> dict:
    """Balance gains K (len(masses) x 4) for s = [z, v - v_ref, phi, phi_dot] and yaw gains Kw (len x 2) for
    [integral of yaw-rate error, yaw-rate error]; torque = -K s (sum of wheels), tau_diff = -Kw e."""
    Qb, Rb = bryson(max_balance, max_tau)
    Qw, Rw = bryson(max_yaw, max_tau_diff)
    K, Kw, poles, info, ff = [], [], [], [], []
    for m in masses:
        p = model.params(float(m), lean)
        Ad, Bd = c2d(*balance_model(p), dt)
        k, _ = dlqr(Ad, Bd, Qb, Rb)
        Adw, Bdw = c2d(*yaw_model(p), dt)
        kw, _ = dlqr(Adw, Bdw, Qw, Rw)
        K.append(k[0]); Kw.append(kw[0])
        poles.append(np.linalg.eigvals(Ad - Bd @ k))
        ff.append(accel_feedforward(p))
        info.append(p)
    ff = np.array(ff)
    return dict(masses=np.asarray(masses, dtype=np.float64), K=np.array(K), Kw=np.array(Kw),
                c_phi=ff[:, 0], c_tau=ff[:, 1], poles=np.array(poles), params=info, dt=dt)


def accel_feedforward(p: dict) -> tuple[float, float]:
    """Lean and torque that a constant acceleration a needs (steady state of the linear model):
    phi = c_phi * a,  tau = c_tau * a   with  c_tau = r a11,  c_phi = (a12 + r a11) / (M g l)."""
    M, l, r = p["M"], p["l"], p["r"]
    a11 = M + p["m_w"] + p["I_w"] / r**2
    return (M * l + r * a11) / (M * G * l), r * a11

