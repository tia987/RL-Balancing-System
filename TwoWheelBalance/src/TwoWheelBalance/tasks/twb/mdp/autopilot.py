"""Autopilot velocity command: mdp/autopilot.py

A drop-in replacement for Isaac Lab's UniformVelocityCommand, with four modes:

  mode="off"        exactly UniformVelocityCommand (default, so training does not change)
  mode="random"     an autopilot speed profile for training: a sequence of driving events, each held for
                    resampling_time_range seconds -- free driving (free_speed), a slow zone (slow_speed) or a stop --
                    with smooth ramps between them (accel_max when speeding up, decel_max when slowing down)
  mode="profile"    the same fixed profile for every robot, timed from the start of its episode, e.g. for
                    `make eval EVAL_SCENARIO=autopilot`: (duration [s], speed [m/s]) or
                    (duration [s], speed [m/s], turning [rad/s]) segments, the speed ramped like above;
                    after the last segment the last values are held
  mode="deviation"  like profile, with the segments of `deviation` instead of `profile`: what a rider adds to an
                    autopilot (faster / slower / more left / more right), for `make eval EVAL_SCENARIO=shared`

Turning (w_z): as in UniformVelocityCommand (uniform range or heading control) unless the profile gives it.
p_straight = share of the segments that drive straight (w_z = 0) when the turning rate is drawn from the uniform
range; standing robots get a zero target and slow down along the ramp instead of jumping to zero.
keep_on_reset (mode off): a robot that restarts keeps its command, used by the sweep scenarios of make eval.

It is used in two places:
  commands.base_velocity  (all tasks) what the rider wants. Everything that reads it follows it without other
                          changes: the PID and the LQR track it, the reward tracks it, and in the rider tasks the
                          mannequin leans for its v_x (lean curve in env_cfg_rider.py).
  commands.autopilot      (Twowheelbalance-Twb-Shared only) the autopilot's base trajectory, which
                          mdp/shared_control.py fuses with the rider's part.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class AutopilotCommand(UniformVelocityCommand):
    cfg: "AutopilotCommandCfg"

    def __init__(self, cfg: "AutopilotCommandCfg", env):
        super().__init__(cfg, env)
        if cfg.mode not in ("off", "random", "profile", "deviation"):
            raise ValueError(f"AutopilotCommand: mode must be off, random, profile or deviation, not {cfg.mode!r}")
        self._fixed = cfg.mode in ("profile", "deviation")      # every robot follows the same timed segments
        n, dev = self.num_envs, self.device
        self._v_target = torch.zeros(n, device=dev)     # speed the autopilot is heading for
        self._v_now = torch.zeros(n, device=dev)        # ramped speed = the command
        self._has_command = torch.zeros(n, dtype=torch.bool, device=dev)   # False until the robot's first reset
        seg = [tuple(float(x) for x in s) for s in ((cfg.deviation if cfg.mode == "deviation" else cfg.profile) or ((1.0, 0.0),))]
        self._seg_end = torch.tensor([s[0] for s in seg], device=dev).cumsum(0)
        self._seg_speed = torch.tensor([s[1] for s in seg], device=dev)
        # turning rate per segment; None = no segment gives one, then w_z is left to UniformVelocityCommand
        self._seg_turn = torch.tensor([s[2] if len(s) > 2 else 0.0 for s in seg], device=dev) if any(len(s) > 2 for s in seg) else None
        p = torch.tensor([cfg.p_free, cfg.p_slow, cfg.p_stop], device=dev, dtype=torch.float32)
        self._p_cum = (p / p.sum()).cumsum(0)

    def __str__(self) -> str:
        return super().__str__().replace("UniformVelocityCommand", f"AutopilotCommand (mode={self.cfg.mode})")

    # ---------------------------------------------------------------- targets
    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)          # w_z, heading target, standing robots (and v_x for mode off)
        if self.cfg.p_straight > 0.0:               # some segments drive straight
            straight = torch.rand(len(env_ids), device=self.device) < self.cfg.p_straight
            turn = self.vel_command_b[env_ids, 2]
            self.vel_command_b[env_ids, 2] = torch.where(straight, torch.zeros_like(turn), turn)
        if self.cfg.mode != "random":
            return
        k = len(env_ids)
        u = torch.rand(k, device=self.device)
        free = torch.empty(k, device=self.device).uniform_(*self.cfg.free_speed)
        slow = torch.empty(k, device=self.device).uniform_(*self.cfg.slow_speed)
        target = torch.where(u < self._p_cum[0], free, torch.where(u < self._p_cum[1], slow, torch.zeros_like(u)))
        self._v_target[env_ids] = torch.where(self.is_standing_env[env_ids], torch.zeros_like(target), target)

    def _update_command(self):
        if self.cfg.mode == "off":
            return super()._update_command()
        c = self.cfg
        dt = self._env.step_dt
        if self._fixed:
            t = self._env.episode_length_buf.float() * dt
            i = torch.searchsorted(self._seg_end, t, right=True).clamp(max=len(self._seg_speed) - 1)
            self._v_target[:] = self._seg_speed[i]
        if c.accel_max > 0.0:
            # speeding up (away from zero) with accel_max, slowing down / reversing with decel_max
            up = (self._v_target.abs() > self._v_now.abs()) & (self._v_target * self._v_now >= 0)
            rate = torch.where(up, torch.full_like(self._v_now, c.accel_max), torch.full_like(self._v_now, c.decel_max))
            self._v_now += (self._v_target - self._v_now).clamp(-rate * dt, rate * dt)
        else:
            self._v_now[:] = self._v_target
        self.vel_command_b[:, 0] = self._v_now
        self.vel_command_b[:, 1] = 0.0
        # turning: as in UniformVelocityCommand (heading control for heading robots), no turning when standing
        if c.heading_command:
            ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            heading_error = math_utils.wrap_to_pi(self.heading_target[ids] - self.robot.data.heading_w.torch[ids])
            self.vel_command_b[ids, 2] = torch.clip(c.heading_control_stiffness * heading_error,
                                                    min=c.ranges.ang_vel_z[0], max=c.ranges.ang_vel_z[1])
        if self._fixed and self._seg_turn is not None:   # the profile gives the turning rate
            self.vel_command_b[:, 2] = self._seg_turn[i]
        if c.mode == "random":                       # profile: every robot follows the profile, nobody stands
            standing = self.is_standing_env.nonzero(as_tuple=False).flatten()
            self.vel_command_b[standing, 2] = 0.0

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = slice(None) if env_ids is None else env_ids
        before, had = self.vel_command_b[ids].clone(), self._has_command[ids].clone()
        extras = super().reset(env_ids)              # metrics + new targets
        if self.cfg.keep_on_reset:                   # a robot that restarts (e.g. after a fall) keeps what it was asked
            self.vel_command_b[ids] = torch.where(had.unsqueeze(1), before, self.vel_command_b[ids])
        self._has_command[ids] = True
        self._v_now[ids] = 0.0                       # a reset robot stands still: the ramp starts from zero
        if self._fixed:
            self._v_target[ids] = self._seg_speed[0]
        return extras


@configclass
class AutopilotCommandCfg(UniformVelocityCommandCfg):
    class_type: type = AutopilotCommand
    mode: str = "off"                          # "off" | "random" | "profile" | "deviation"
    # mode random: what the autopilot does in each segment (held for resampling_time_range seconds)
    free_speed: tuple = (0.6, 1.3)             # m/s, free driving
    slow_speed: tuple = (0.2, 0.6)             # m/s, slow zone (crowd, doorway, ...)
    p_free: float = 0.5                        # probabilities of free / slow / stop (normalised)
    p_slow: float = 0.3
    p_stop: float = 0.2
    # ramps (both modes); accel_max <= 0 gives steps
    accel_max: float = 0.8                     # m/s^2 when speeding up
    decel_max: float = 1.2                     # m/s^2 when slowing down
    # mode off: True = a robot that is reset keeps its command instead of drawing a new one (make eval sweep: every
    # robot is asked ONE speed for the whole evaluation, so falls are counted against the speed that caused them)
    keep_on_reset: bool = False
    # share of the segments that drive straight (w_z = 0) when w_z is drawn from ranges.ang_vel_z (no heading control)
    p_straight: float = 0.0
    # mode profile: (duration [s], speed [m/s]) or (duration, speed, turning [rad/s]) segments, same for every robot,
    # from the start of its episode
    profile: tuple = ((6.0, 1.0), (5.0, 0.4), (4.0, 0.0), (5.0, 1.2))
    # mode deviation: the same kind of segments, used instead of profile (what a rider adds to an autopilot)
    deviation: tuple = ((18.0, 0.0),)
