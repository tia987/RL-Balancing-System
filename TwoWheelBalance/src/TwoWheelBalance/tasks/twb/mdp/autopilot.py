"""Autopilot velocity command: mdp/autopilot.py

A drop-in replacement for Isaac Lab's UniformVelocityCommand, with four modes:

  mode="off"        exactly UniformVelocityCommand (default, so training does not change)
  mode="random"     an autopilot speed profile for training: a sequence of driving events, each held for
                    resampling_time_range seconds -- free driving (free_speed), a slow zone (slow_speed) or a stop --
                    with smooth ramps between them (accel_max when speeding up, decel_max when slowing down)
  mode="profile"    a fixed profile, timed from the start of each robot's episode, e.g. for
                    `make eval EVAL_SCENARIO=autopilot`: (duration [s], speed [m/s]) or
                    (duration [s], speed [m/s], turning [rad/s]) segments, the speed ramped like above;
                    after the last segment the last values are held.
                    `profile` can also hold SEVERAL such profiles ("tracks"): robot i then follows track i mod K, so
                    one evaluation drives all K tracks with the robots split evenly between them.
  mode="deviation"  like profile, with the segments of `deviation` instead of `profile`: what a rider adds to an
                    autopilot (faster / slower / more left / more right), for `make eval EVAL_SCENARIO=shared`.
                    With several tracks, track k of `deviation` goes with track k of the autopilot's `profile`.

Turning (w_z): as in UniformVelocityCommand (uniform range or heading control) unless the profile gives it.
p_straight = share of the segments that drive straight (w_z = 0) when the turning rate is drawn from the uniform
range; standing robots get a zero target and slow down along the ramp instead of jumping to zero.
keep_on_reset (mode off): a robot that restarts keeps its command, used by the sweep scenarios of make eval.
lin_vel_x_env (mode off): None, or one (lowest, highest) forward speed per robot instead of ranges.lin_vel_x. Set by
mdp/lp_curriculum.py (Twb-Shared), so that each rider asks for speeds from the speed bin of its robot's cell.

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


def _tracks(spec) -> list[list[tuple[float, ...]]]:
    """profile / deviation as a list of tracks, each a list of (duration, speed[, turning]) segments.
    spec is one track (a tuple of segments) or several (a tuple of tuples of segments)."""
    spec = spec or ((1.0, 0.0),)
    several = isinstance(spec[0][0], (tuple, list))
    return [[tuple(float(x) for x in seg) for seg in track] for track in (spec if several else (spec,))]


class AutopilotCommand(UniformVelocityCommand):
    cfg: "AutopilotCommandCfg"

    def __init__(self, cfg: "AutopilotCommandCfg", env):
        super().__init__(cfg, env)
        if cfg.mode not in ("off", "random", "profile", "deviation"):
            raise ValueError(f"AutopilotCommand: mode must be off, random, profile or deviation, not {cfg.mode!r}")
        self._fixed = cfg.mode in ("profile", "deviation")      # the robots follow fixed timed tracks
        n, dev = self.num_envs, self.device
        self._v_target = torch.zeros(n, device=dev)     # speed the autopilot is heading for
        self._v_now = torch.zeros(n, device=dev)        # ramped speed = the command
        self._has_command = torch.zeros(n, dtype=torch.bool, device=dev)   # False until the robot's first reset
        # fixed tracks (modes profile / deviation): one row per track, padded with its last segment
        tracks = _tracks(cfg.deviation if cfg.mode == "deviation" else cfg.profile)
        n_seg = max(len(t) for t in tracks)
        self._seg_end = torch.full((len(tracks), n_seg), 1.0e9, device=dev)
        self._seg_speed = torch.zeros(len(tracks), n_seg, device=dev)
        self._seg_turn = torch.zeros(len(tracks), n_seg, device=dev)
        for k, track in enumerate(tracks):
            pad = [track[-1]] * (n_seg - len(track))
            self._seg_end[k, : len(track)] = torch.tensor([seg[0] for seg in track], device=dev).cumsum(0)
            self._seg_speed[k] = torch.tensor([seg[1] for seg in track + pad], device=dev)
            self._seg_turn[k] = torch.tensor([seg[2] if len(seg) > 2 else 0.0 for seg in track + pad], device=dev)
        # turning: only if some segment gives it, otherwise w_z is left to UniformVelocityCommand
        self._turn_given = any(len(seg) > 2 for track in tracks for seg in track)
        self.track = torch.arange(n, device=dev) % len(tracks)          # robot i follows track i mod K
        self._robot_seg_end = self._seg_end[self.track].contiguous()
        p = torch.tensor([cfg.p_free, cfg.p_slow, cfg.p_stop], device=dev, dtype=torch.float32)
        self._p_cum = (p / p.sum()).cumsum(0)
        # mode off: per-robot forward speed range (num_envs x 2), None = ranges.lin_vel_x for every robot.
        # mdp/lp_curriculum.py fills it with the speed bin of each robot's cell.
        self.lin_vel_x_env: torch.Tensor | None = None

    def __str__(self) -> str:
        return super().__str__().replace("UniformVelocityCommand", f"AutopilotCommand (mode={self.cfg.mode})")

    # ---------------------------------------------------------------- targets
    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)          # w_z, heading target, standing robots (and v_x for mode off)
        per_robot = getattr(self, "lin_vel_x_env", None)
        if self.cfg.mode == "off" and per_robot is not None:              # each robot its own range (lp_curriculum)
            lo_hi = per_robot[env_ids]
            u = torch.rand(len(env_ids), device=self.device)
            self.vel_command_b[env_ids, 0] = lo_hi[:, 0] + u * (lo_hi[:, 1] - lo_hi[:, 0])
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
            t = self._env.episode_length_buf.float().unsqueeze(1) * dt
            i = torch.searchsorted(self._robot_seg_end, t.contiguous(), right=True).squeeze(1)
            i = i.clamp(max=self._seg_end.shape[1] - 1)
            self._v_target[:] = self._seg_speed[self.track, i]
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
        if self._fixed and self._turn_given:         # the track gives the turning rate
            self.vel_command_b[:, 2] = self._seg_turn[self.track, i]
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
            self._v_target[ids] = self._seg_speed[self.track[ids], 0]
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
    # mode profile: (duration [s], speed [m/s]) or (duration, speed, turning [rad/s]) segments from the start of the
    # episode; or a tuple of several such tracks (robot i follows track i mod K)
    profile: tuple = ((6.0, 1.0), (5.0, 0.4), (4.0, 0.0), (5.0, 1.2))
    # mode deviation: the same kind of segments, used instead of profile (what a rider adds to an autopilot)
    deviation: tuple = ((18.0, 0.0),)
    # names of the tracks, only for the plots of make eval
    track_names: tuple = ()