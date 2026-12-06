"""LQR baseline as an action term: mdp/lqr_action.py

Like the PID (mdp/pid_action.py), the term ignores what the policy outputs and computes the wheel torques itself, from
the same sensors and the same velocity command. The difference is how the gains are found: they come from a model of
chair + rider (mdp/lqr_design.py, numbers read from the robot's URDF) and the discrete LQR, not from hand tuning.

    reference   v_ref follows the command through a critically damped 2nd-order filter (omega = ref_omega), with
                |acceleration| <= accel_max: a calm start, and the controller knows the acceleration a_ref it asks for
    states      s = [ z, v - v_ref, phi - c_phi * a_ref, theta_dot - c_phi * j_ref ]
                  z      integral of the speed error (removes steady errors: leaning rider, slopes, ...)
                  v      speed of the axle  (base speed minus the pitch rate times the axle-to-base distance)
                  phi    chair pitch from gravity (default), or the angle axle -> centre of mass (use_balance_pitch)
                  c_phi * a_ref  = lean that the requested acceleration needs (feedforward, same model)
    balance     tau_sum  = c_tau * a_ref - K s           (K: 4 gains from the discrete Riccati equation)
    turning     tau_diff = -(Kw0 * integral of (w_z - w*_z) + Kw1 * (w_z - w*_z))
    wheels      tau_left = (tau_sum - tau_diff) / 2, tau_right = (tau_sum + tau_diff) / 2, clipped to +-144 N.m

Default ("nominal"): one set of gains for an 80 kg rider and the pitch from the IMU, i.e. exactly the information the
PID has. schedule_on_mass=True picks the gains for the actual rider mass and use_balance_pitch=True uses the centre of
mass angle (mdp.balance_error): the same rider information the RL teacher policy gets as privileged observations.
It runs at the policy rate (60 Hz), so `make eval` with this task gives the same table as for the policy and the PID.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointEffortActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointEffortAction
from isaaclab.utils import configclass

from .lqr_design import ChairModel, gain_table
from .rider import balance_error


def _t(x):
    """Isaac Lab 3.0 wraps data buffers; return the torch tensor either way."""
    return x.torch if hasattr(x, "torch") else x


def _rider_split(env_cfg) -> dict[str, float]:
    """{body name: share of the rider mass}, read from the rider_mass event of the task (same split as the simulator)."""
    ev = getattr(getattr(env_cfg, "events", None), "rider_mass", None)
    if ev is None:
        return {}
    fractions = ev.params.get("mass_fractions")
    if fractions:
        return dict(fractions)
    names = getattr(ev.params.get("asset_cfg"), "body_names", None) or []
    return {n: 1.0 for n in ([names] if isinstance(names, str) else names)}


class LQRBalanceAction(JointEffortAction):
    cfg: "LQRBalanceActionCfg"

    def __init__(self, cfg: "LQRBalanceActionCfg", env):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        names = self._joint_names
        self._right = torch.tensor([cfg.right_wheel_pattern in nm for nm in names], device=dev)
        if self._right.sum() != 1:
            raise ValueError(f"LQRBalanceAction: cannot tell the right wheel from {names}")

        # ---- model + gain table (once, on the CPU, float64)
        urdf = cfg.urdf_path or self._asset.cfg.spawn.asset_path
        split = cfg.rider_fractions if cfg.rider_fractions is not None else _rider_split(env.cfg)
        model = ChairModel(urdf, split, hip_joint=cfg.hip_joint)
        lo, hi, step = cfg.mass_grid
        grid = np.arange(lo, hi + 1e-9, step)
        tab = gain_table(model, grid, env.step_dt, lean=cfg.design_lean,
                                    max_balance=cfg.max_balance, max_tau=cfg.max_tau,
                                    max_yaw=cfg.max_yaw, max_tau_diff=cfg.max_tau_diff)
        f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self._grid_lo, self._grid_step, self._grid_n = float(lo), float(step), len(grid)
        self._K, self._Kw = f32(tab["K"]), f32(tab["Kw"])
        self._c_phi, self._c_tau = f32(tab["c_phi"]), f32(tab["c_tau"])
        self._h = float(-model.z_axle)              # base origin above the axle [m]
        self._r = float(model.r)
        self._m_nominal = torch.full((n,), float(cfg.nominal_mass), device=dev)

        # ---- controller state
        self._z = torch.zeros(n, device=dev)        # integral of the speed error [m]
        self._zw = torch.zeros(n, device=dev)       # integral of the yaw-rate error [rad]
        self._v_ref = torch.zeros(n, device=dev)
        self._a_ref = torch.zeros(n, device=dev)

        # ---- print the design once (goes into the log of `make eval`)
        show = [m for m in (40.0, 80.0, 120.0) if lo <= m <= hi]
        lines = [f"[LQR] model from {urdf}, rider split {split}, dt {env.step_dt:.4f} s, "
                 f"{'gains per rider mass' if cfg.schedule_on_mass else f'gains for {cfg.nominal_mass:.0f} kg'}, "
                 f"pitch = {'centre-of-mass angle' if cfg.use_balance_pitch else 'IMU'}"]
        for m in show:
            i = int(round((m - lo) / step))
            p = tab["params"][i]
            cont = np.log(np.abs(tab["poles"][i])) / env.step_dt
            lines.append(f"[LQR] {m:5.0f} kg: K = {np.round(tab['K'][i], 1).tolist()}  Kw = {np.round(tab['Kw'][i], 1).tolist()}  "
                         f"closed-loop rates {np.round(np.sort(cont), 1).tolist()} 1/s  (body {p['M']:.0f} kg, CoM {p['l']:.3f} m above axle)")
        print("\n".join(lines), flush=True)

    # ------------------------------------------------------------------ gains for each robot's rider
    def _gains(self, m: torch.Tensor):
        x = ((m - self._grid_lo) / self._grid_step).clamp(0.0, self._grid_n - 1.000001)
        i = x.floor().long()
        f = (x - i).unsqueeze(1)
        lerp = lambda tab: tab[i] * (1 - f) + tab[i + 1] * f
        return lerp(self._K), lerp(self._Kw), lerp(self._c_phi.unsqueeze(1))[:, 0], lerp(self._c_tau.unsqueeze(1))[:, 0]

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions            # the policy output is kept only for the last-action observation
        c, data, env = self.cfg, self._asset.data, self._env
        dt = env.step_dt
        g = _t(data.projected_gravity_b)
        w = _t(data.root_ang_vel_b)
        v_b = _t(data.root_lin_vel_b)
        cmd = env.command_manager.get_command(c.command_name)

        theta = torch.atan2(g[:, 0], -g[:, 2])    # chair pitch, positive = leaning forward
        theta_dot = w[:, 1]
        mass = env.rider_mass if (c.schedule_on_mass and hasattr(env, "rider_mass")) else self._m_nominal
        K, Kw, c_phi, c_tau = self._gains(mass)

        # reference: critically damped 2nd-order filter of the command, acceleration limited
        if c.ref_omega > 0.0:
            wr = c.ref_omega
            jerk = wr * wr * (cmd[:, 0] - self._v_ref) - 2.0 * wr * self._a_ref
            a_new = (self._a_ref + jerk * dt).clamp(-c.accel_max, c.accel_max)
            jerk = (a_new - self._a_ref) / dt
            self._v_ref = self._v_ref + self._a_ref * dt
            self._a_ref = a_new
            a_ff, j_ff = (self._a_ref, jerk) if c.feedforward else (torch.zeros_like(jerk), torch.zeros_like(jerk))
        else:
            self._v_ref = cmd[:, 0].clone()
            a_ff = j_ff = torch.zeros_like(theta)

        # speed of the axle
        if c.speed_source == "wheels":
            wheel = _t(data.joint_vel)[:, self._joint_ids]
            v = self._r * (c.wheel_sign * wheel.mean(1) + theta_dot)
        else:
            v = v_b[:, 0] - self._h * theta_dot
        phi = balance_error(env) if c.use_balance_pitch else theta

        e_v = v - self._v_ref
        self._z = (self._z + e_v * dt).clamp(-c.integral_max, c.integral_max)
        s = torch.stack([self._z, e_v, phi - c_phi * a_ff, theta_dot - c_phi * j_ff], dim=1)
        tau_sum = c_tau * a_ff - (K * s).sum(1)

        e_w = w[:, 2] - cmd[:, 2]
        self._zw = (self._zw + e_w * dt).clamp(-c.yaw_integral_max, c.yaw_integral_max)
        tau_diff = -(Kw[:, 0] * self._zw + Kw[:, 1] * e_w)

        right = (tau_sum + tau_diff) / 2
        left = (tau_sum - tau_diff) / 2
        tau = torch.where(self._right.unsqueeze(0), right.unsqueeze(1), left.unsqueeze(1))
        self._processed_actions[:] = (c.wheel_sign * tau).clamp(-c.tau_max, c.tau_max)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._z[env_ids] = 0.0
        self._zw[env_ids] = 0.0
        self._v_ref[env_ids] = 0.0
        self._a_ref[env_ids] = 0.0


@configclass
class LQRBalanceActionCfg(JointEffortActionCfg):
    class_type: type = LQRBalanceAction
    command_name: str = "base_velocity"
    right_wheel_pattern: str = "right"   # substring of the right wheel joint name
    wheel_sign: float = 1.0              # set to -1.0 if the chair drives away the wrong way (same as the PID)
    tau_max: float = 144.0               # motor limit per wheel [N.m]
    # --- model (None = read from the robot asset / the task's rider_mass event)
    urdf_path: str | None = None
    rider_fractions: dict | None = None
    hip_joint: str = "rider_joint"
    design_lean: float = 0.0             # rider lean [rad] the model is linearised at
    mass_grid: tuple = (0.0, 150.0, 5.0)  # rider masses [kg] of the gain table (lo, hi, step)
    # --- what the controller may know
    schedule_on_mass: bool = False       # True: gains for the actual rider mass (privileged, like the RL teacher)
    nominal_mass: float = 80.0           # rider mass [kg] of the single gain set when schedule_on_mass is False
    use_balance_pitch: bool = False      # True: pitch state = centre-of-mass angle (privileged, like the RL teacher)
    speed_source: str = "base"           # "base": base speed minus pitch rate * lever (same sensor as the PID)
                                         # "wheels": wheel encoders + IMU
    # --- LQR weights (Bryson: largest acceptable value of each state / input)
    max_balance: tuple = (0.3, 0.2, 0.10, 1.0)  # integral [m], speed error [m/s], pitch [rad], pitch rate [rad/s]
    max_tau: float = 60.0                       # sum of the wheel torques [N.m]
    max_yaw: tuple = (0.3, 0.3)                 # integral of yaw-rate error [rad], yaw-rate error [rad/s]
    max_tau_diff: float = 30.0                  # torque difference right - left [N.m]
    integral_max: float = 1.0                   # anti-windup of the speed integral [m]
    yaw_integral_max: float = 0.5               # anti-windup of the yaw integral [rad]
    # --- reference
    ref_omega: float = 2.0               # rad/s of the reference filter (0 = use the command directly)
    accel_max: float = 1.0               # largest acceleration of the reference [m/s^2]
    feedforward: bool = True             # add the lean / torque the reference acceleration needs

