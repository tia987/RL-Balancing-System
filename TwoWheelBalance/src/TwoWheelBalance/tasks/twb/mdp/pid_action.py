"""PID baseline as an action term: mdp/pid_action.py

The term ignores what the policy outputs and computes the wheel torques itself with a cascaded PID:

    outer loop (speed):   e_v = v*_x - v_x ;  I += e_v dt
                          theta_ref = clip(kv * e_v + ki * I, +-theta_max)      lean forward to speed up
    inner loop (balance): tau_sum = k_theta * (theta - theta_ref) + kd * theta_dot
    turning:              tau_diff = kw * (w*_z - w_z)
    wheels:               tau_left = (tau_sum - tau_diff) / 2,  tau_right = (tau_sum + tau_diff) / 2,  clipped to +-144 N.m

theta is the chair pitch from the projected gravity (positive = leaning forward), theta_dot the pitch rate (IMU),
v_x the forward speed of the base, w_z its yaw rate. It runs at the policy rate (60 Hz) and sees the same command
as the policy, so `make eval` with a PID task gives the same table as for the policy.
The gains are fixed: that is the point of the baseline.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointEffortAction
from isaaclab.envs.mdp.actions.actions_cfg import JointEffortActionCfg
from isaaclab.utils import configclass


def _t(x):
    """Isaac Lab 3.0 wraps data buffers; return the torch tensor either way."""
    return x.torch if hasattr(x, "torch") else x


class PIDBalanceAction(JointEffortAction):
    cfg: "PIDBalanceActionCfg"

    def __init__(self, cfg: "PIDBalanceActionCfg", env):
        super().__init__(cfg, env)
        self._integral = torch.zeros(self.num_envs, device=self.device)
        self._theta_ref = torch.zeros(self.num_envs, device=self.device)
        names = self._joint_names
        self._right = torch.tensor([cfg.right_wheel_pattern in n for n in names], device=self.device)
        if self._right.sum() != 1:
            raise ValueError(f"PIDBalanceAction: cannot tell the right wheel from {names}")

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions            # the policy output is kept only for the last-action observation
        c, data = self.cfg, self._asset.data
        dt = self._env.step_dt
        g = _t(data.projected_gravity_b)
        w = _t(data.root_ang_vel_b)
        v = _t(data.root_lin_vel_b)
        cmd = self._env.command_manager.get_command(c.command_name)

        theta = torch.atan2(g[:, 0], -g[:, 2])    # pitch, positive = leaning forward
        theta_dot = w[:, 1]
        e_v = cmd[:, 0] - v[:, 0]
        self._integral = (self._integral + e_v * dt).clamp(-c.integral_max, c.integral_max)
        self._theta_ref = (c.kv * e_v + c.ki * self._integral).clamp(-c.theta_max, c.theta_max)
        tau_sum = c.k_theta * (theta - self._theta_ref) + c.kd * theta_dot
        tau_diff = c.kw * (cmd[:, 2] - w[:, 2])

        right = (tau_sum + tau_diff) / 2
        left = (tau_sum - tau_diff) / 2
        tau = torch.where(self._right.unsqueeze(0), right.unsqueeze(1), left.unsqueeze(1))
        self._processed_actions[:] = (c.wheel_sign * tau).clamp(-c.tau_max, c.tau_max)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._integral[env_ids] = 0.0
        self._theta_ref[env_ids] = 0.0


@configclass
class PIDBalanceActionCfg(JointEffortActionCfg):
    class_type: type = PIDBalanceAction
    command_name: str = "base_velocity"
    right_wheel_pattern: str = "right"   # substring of the right wheel joint name
    wheel_sign: float = 1.0              # set to -1.0 if the chair drives away the wrong way
    # gains: best of a grid search in the planar model (tools/rider2d), 80 kg, flat; see PID_BASELINE.md
    k_theta: float = 700.0               # N.m per rad of pitch error (both wheels together)
    kd: float = 80.0                     # N.m per rad/s of pitch rate
    kv: float = 0.10                     # rad of lean per m/s of speed error
    ki: float = 0.05                     # rad of lean per (m/s * s) of integrated speed error
    integral_max: float = 2.0            # anti-windup [m]
    theta_max: float = 0.25              # largest lean the speed loop may ask for [rad]
    kw: float = 60.0                     # N.m per rad/s of yaw-rate error
    tau_max: float = 144.0               # motor limit per wheel [N.m]

