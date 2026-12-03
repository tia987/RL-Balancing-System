"""Velocity command whose success rate counts falls as failures: mdp/commands.py

Isaac Lab's UniformVelocityCommand (commit 83df17e) decides success when an episode ends:
    success = episode-mean |v*_xy - v_xy| < vel_xy_success_threshold  and  episode-mean |w*_z - w_z| < vel_yaw_success_threshold
It does not look at why the episode ended, so a chair that tracked well for 15 s and then fell counts as a success.
This subclass adds: success only if the episode was NOT ended by a termination term (bad_orientation = fall).
Time-outs are fine. Optionally the first `warmup_s` seconds of every episode are left out of the error average.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass


class TwbVelocityCommand(UniformVelocityCommand):
    cfg: "TwbVelocityCommandCfg"

    def _update_metrics(self):
        # skip the first warmup_s seconds (start-up from the random initial pose)
        warm = self._env.episode_length_buf * self._env.step_dt < self.cfg.warmup_s
        if not warm.any():
            return super()._update_metrics()
        xy, yaw, n = self._error_xy_sum.clone(), self._error_yaw_sum.clone(), self._step_count.clone()
        super()._update_metrics()
        self._error_xy_sum[warm], self._error_yaw_sum[warm], self._step_count[warm] = xy[warm], yaw[warm], n[warm]

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        # terminated = ended by a termination term that is not a time-out (here: bad_orientation, i.e. a fall).
        # The termination manager has already run in this step when the command manager resets.
        tm = getattr(self._env, "termination_manager", None)          # not there yet during construction
        fell = tm.terminated[env_ids] if tm is not None else torch.zeros_like(self._step_count[env_ids], dtype=torch.bool)
        denom = self._step_count[env_ids].clamp_min(1.0)
        mean_error_xy = self._error_xy_sum[env_ids] / denom
        mean_error_yaw = self._error_yaw_sum[env_ids] / denom
        tracked = (mean_error_xy < self.cfg.vel_xy_success_threshold) & (mean_error_yaw < self.cfg.vel_yaw_success_threshold)
        if self.cfg.falls_are_failures:
            tracked &= ~fell
        # same bookkeeping as the parent class, with our success value
        self.metrics["error_vel_xy"][env_ids] = mean_error_xy
        self.metrics["error_vel_yaw"][env_ids] = mean_error_yaw
        self.metrics["success_rate"][env_ids] = tracked.float()
        extras = super(UniformVelocityCommand, self).reset(env_ids)   # CommandTerm.reset: logs, zeros, resamples
        self._env.extras.setdefault("log", {})["Metrics/success_rate"] = extras.pop("success_rate")
        self._env.extras["log"]["Metrics/fall_rate"] = fell.float().mean().item()
        self._error_xy_sum[env_ids] = 0.0
        self._error_yaw_sum[env_ids] = 0.0
        self._step_count[env_ids] = 0.0
        return extras


@configclass
class TwbVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = TwbVelocityCommand
    falls_are_failures: bool = True
    warmup_s: float = 0.0     # e.g. 2.0 to leave out the start-up; 0 = same averaging as Isaac Lab

