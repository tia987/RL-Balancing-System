"""Shared control (meeting 13): mdp/shared_control.py, used by the task Twowheelbalance-Twb-Shared.

Two parties tell the chair where to go:
    autopilot   a base trajectory: forward speed v_auto and turning rate w_auto      (commands.autopilot)
    rider       what the person adds to it: the speed their lean asks for (v_lean, read from the mannequin's
                intended lean exactly as in the Rider task) and the handlebar w_handle  (commands.base_velocity)

SharedReferenceCommand (commands.reference) fuses them into the ONE reference that the reward tracks:

    v_ref = clamp(v_auto + a_v * v_lean,   v_limits)          a_v = how much the lean counts      (0 .. 1)
    w_ref = clamp(w_auto + a_w * w_handle, w_limits)          a_w = how much the handlebar counts (0 .. 1)

The two numbers (a_v, a_w) are the rider's authority. They are the dial between the cases of the meeting:
    no autopilot,   a = (1, 1)   today's Rider task: the lean and the handlebar are the whole command
    autopilot on,   a = (1, 1)   A: the autopilot drives the base trajectory, the rider goes faster / slower / more
                                 left / more right on top of it
    autopilot on,   a = (0, 1)   C: handlebar + autopilot. The lean is switched off: it is a disturbance, not a command
    autopilot on,   a = (0, 0)   B: autopilot only, whatever the rider does is a disturbance
"No autopilot" needs no extra flag: the autopilot's part is then simply zero, and so is what the policy sees of it.

What the policy is given: the autopilot's (v_auto, w_auto) and the authority (a_v, a_w), next to the measured lean
and the handlebar it already has (autopilot_obs, authority_obs). It is NOT given the reference: how the inputs are
fused is only in the reward, the policy has to learn it.

In training (cfg below) every robot draws, when its episode starts: whether there is an autopilot (p_autopilot) and,
if there is one, the rider's authority (authority_v, authority_w: a share p_ends of the robots gets exactly the lowest
or the highest value, i.e. the switch positions "off" and "on", the rest anything between). Without an autopilot the
rider has full say (1, 1): the lean only ever counts less when something else drives (full_say_without_autopilot;
the first Shared run, 10 Dec, drew the authority for every robot and learned to brake against the lean, see the
analysis of that run). In make eval authority and autopilot are fixed per scenario.

What the rider wants in training:
    no autopilot    as in the Rider task: any speed / turning rate, a new wish every 10 s (commands.base_velocity)
    autopilot on    the rider DEVIATES from the autopilot, the way a person would: most of the time they just agree
                    (add nothing, share p_agree), now and then they want to go faster or slower (deviation_v) or more
                    left or right (deviation_w), each wish held for deviation_time_range seconds. This term writes
                    the wish into commands.base_velocity, so the mannequin leans for it and the policy feels it on
                    the handlebar exactly as in the Rider task.
In make eval (scenarios shared*) both parties follow fixed tracks instead (env_cfg_shared.py, TRACKS).

Put this file in  TwoWheelBalance/src/TwoWheelBalance/tasks/twb/mdp/shared_control.py
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from .rider_body import rider_intent_speed


def _t(x):
    """Isaac Lab 3.0 data fields are proxy arrays with a .torch view."""
    return x.torch if hasattr(x, "torch") else x


class SharedReferenceCommand(CommandTerm):
    cfg: "SharedReferenceCommandCfg"

    def __init__(self, cfg: "SharedReferenceCommandCfg", env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        n, dev = self.num_envs, self.device
        self.reference = torch.zeros(n, 3, device=dev)   # (v_ref, 0, w_ref): the command of this term
        self.authority = torch.ones(n, 2, device=dev)    # (a_v, a_w)
        self.autopilot = torch.zeros(n, 2, device=dev)   # (v_auto, w_auto); zero for robots without an autopilot
        self.rider = torch.zeros(n, 2, device=dev)       # (v_lean, w_handle): what the rider adds
        self.wish = torch.zeros(n, device=dev)           # speed the rider would get if the lean counted fully
        self.autopilot_on = torch.zeros(n, device=dev)   # 1 = this robot has an autopilot in this episode
        # logged like Isaac Lab's velocity command, but measured against the shared reference
        self.metrics["error_vel_xy"] = torch.zeros(n, device=dev)
        self.metrics["error_vel_yaw"] = torch.zeros(n, device=dev)
        self.metrics["success_rate"] = torch.zeros(n, device=dev)
        # running sums of the episode, same names as in Isaac Lab's velocity command (mdp.rider_mass_gate reads them)
        self._error_xy_sum = torch.zeros(n, device=dev)
        self._wish = torch.zeros(n, 2, device=dev)       # training: what the rider currently adds to the autopilot (v, w)
        self._wish_left = torch.zeros(n, device=dev)     # seconds until the rider changes their mind
        self._error_yaw_sum = torch.zeros(n, device=dev)
        self._step_count = torch.zeros(n, device=dev)

    def __str__(self) -> str:
        c = self.cfg
        return (f"SharedReferenceCommand: autopilot '{c.autopilot_command}' + authority * rider '{c.rider_command}'\n"
                f"\tshare of robots with an autopilot: {c.p_autopilot}\n"
                f"\tauthority of the lean {c.authority_v}, of the handlebar {c.authority_w}\n"
                f"\tlimits: speed {c.v_limits} m/s, turning {c.w_limits} rad/s")

    @property
    def command(self) -> torch.Tensor:
        """The shared reference (v_ref, 0, w_ref) in the robot's frame. Shape (num_envs, 3)."""
        return self.reference

    # ---------------------------------------------------------------- per episode: who has how much say
    def _pick(self, k: int, lo_hi: tuple) -> torch.Tensor:
        lo, hi = float(lo_hi[0]), float(lo_hi[1])
        value = torch.empty(k, device=self.device).uniform_(lo, hi) if hi > lo else torch.full((k,), lo, device=self.device)
        u = torch.rand(k, device=self.device)
        half = 0.5 * self.cfg.p_ends
        return torch.where(u < half, torch.full_like(value, lo), torch.where(u < 2.0 * half, torch.full_like(value, hi), value))

    def _resample_command(self, env_ids: Sequence[int]):
        k = len(env_ids)
        self.authority[env_ids, 0] = self._pick(k, self.cfg.authority_v)
        self.authority[env_ids, 1] = self._pick(k, self.cfg.authority_w)
        self.autopilot_on[env_ids] = (torch.rand(k, device=self.device) < self.cfg.p_autopilot).float()
        if self.cfg.full_say_without_autopilot:          # nobody else drives: lean and handlebar are the whole command
            auth = self.authority[env_ids]
            self.authority[env_ids] = torch.where(self.autopilot_on[env_ids].unsqueeze(1) > 0.5, auth, torch.ones_like(auth))
        self._wish_left[env_ids] = 0.0                   # a new wish at the first step

    def _new_wishes(self, ids: torch.Tensor):
        """Training, robots with an autopilot: agree (add nothing), or faster/slower, or more left/right."""
        c, k = self.cfg, len(ids)
        rand = lambda lo_hi: torch.empty(k, device=self.device).uniform_(float(lo_hi[0]), float(lo_hi[1]))
        u = torch.rand(k, device=self.device)
        speed = (u >= c.p_agree) & (u < c.p_agree + 0.5 * (1.0 - c.p_agree))
        turn = u >= c.p_agree + 0.5 * (1.0 - c.p_agree)
        self._wish[ids, 0] = torch.where(speed, rand(c.deviation_v), torch.zeros(k, device=self.device))
        self._wish[ids, 1] = torch.where(turn, rand(c.deviation_w), torch.zeros(k, device=self.device))
        self._wish_left[ids] = rand(c.deviation_time_range)

    # ---------------------------------------------------------------- every step: fuse
    def _update_command(self):
        c = self.cfg
        commands = self._env.command_manager
        rider = commands.get_term(c.rider_command)
        if rider.cfg.mode == "off" and c.p_agree < 1.0:  # training: robots with an autopilot get a deviating rider
            self._wish_left -= self._env.step_dt
            on = self.autopilot_on > 0.5
            due = (on & (self._wish_left <= 0.0)).nonzero(as_tuple=False).flatten()
            if len(due) > 0:
                self._new_wishes(due)
            ids = on.nonzero(as_tuple=False).flatten()
            rider.vel_command_b[ids, 0] = self._wish[ids, 0]       # the mannequin leans for this
            rider.vel_command_b[ids, 2] = self._wish[ids, 1]       # and this is on the handlebar
        auto = commands.get_command(c.autopilot_command)
        self.autopilot[:, 0] = self.autopilot_on * auto[:, 0]
        self.autopilot[:, 1] = self.autopilot_on * auto[:, 2]
        self.rider[:, 0] = rider_intent_speed(self._env, c.rider_command)        # what the intended lean asks for
        self.rider[:, 1] = commands.get_command(c.rider_command)[:, 2]           # handlebar
        fused = self.autopilot + self.authority * self.rider
        self.reference[:, 0] = fused[:, 0].clamp(c.v_limits[0], c.v_limits[1])
        self.reference[:, 2] = fused[:, 1].clamp(c.w_limits[0], c.w_limits[1])
        self.wish = self.autopilot[:, 0] + self.rider[:, 0]

    # ---------------------------------------------------------------- logging (Metrics/... in TensorBoard)
    def _update_metrics(self):
        v = _t(self.robot.data.root_lin_vel_b)
        w = _t(self.robot.data.root_ang_vel_b)
        self._error_xy_sum += torch.linalg.norm(self.reference[:, :2] - v[:, :2], dim=-1)
        self._error_yaw_sum += (self.reference[:, 2] - w[:, 2]).abs()
        self._step_count += 1.0

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        steps = self._step_count[env_ids].clamp_min(1.0)
        err_v, err_w = self._error_xy_sum[env_ids] / steps, self._error_yaw_sum[env_ids] / steps
        self.metrics["error_vel_xy"][env_ids] = err_v
        self.metrics["error_vel_yaw"][env_ids] = err_w
        self.metrics["success_rate"][env_ids] = (
            (err_v < self.cfg.vel_xy_success_threshold) & (err_w < self.cfg.vel_yaw_success_threshold)
        ).float()
        extras = super().reset(env_ids)                  # logs and clears the metrics, draws the new authority
        # same TensorBoard card as before (Metrics/success_rate). This term comes after base_velocity and autopilot
        # in the commands config, so its value is the one that is kept: success = the shared reference was tracked.
        self._env.extras.setdefault("log", {})["Metrics/success_rate"] = extras.pop("success_rate")
        self._error_xy_sum[env_ids] = 0.0
        self._error_yaw_sum[env_ids] = 0.0
        self._step_count[env_ids] = 0.0
        return extras


@configclass
class SharedReferenceCommandCfg(CommandTermCfg):
    class_type: type = SharedReferenceCommand
    asset_name: str = "robot"
    rider_command: str = "base_velocity"        # the rider: its v_x is what the mannequin leans for, its w_z the handlebar
    autopilot_command: str = "autopilot"        # the autopilot's base trajectory
    # how often authority and "autopilot yes/no" are drawn again [s]. 20 s = the episode length: once per episode.
    # Shorter (e.g. (5.0, 10.0)) = the lean switch is also flipped in the middle of a drive.
    resampling_time_range: tuple = (20.0, 20.0)
    p_autopilot: float = 0.5                    # share of the robots that have an autopilot (the others: Rider task)
    authority_v: tuple = (0.0, 1.0)             # a_v, how much the lean counts: lowest and highest value
    authority_w: tuple = (0.0, 1.0)             # a_w, how much the handlebar counts
    p_ends: float = 0.6                         # share of robots with exactly the lowest or the highest value (half each)
    # True: robots without an autopilot always get authority (1, 1), i.e. exactly the Rider task. False: they draw it
    # too (run of 10 Dec), which includes "stand still while the rider leans for 2.5 m/s".
    full_say_without_autopilot: bool = True
    # training, robots with an autopilot: what the rider adds (only when the rider's command draws randomly, mode off)
    p_agree: float = 0.4                        # share of the wishes that add nothing (1.0 = rider always agrees)
    deviation_v: tuple = (-1.0, 1.0)            # m/s, faster / slower than the autopilot (half of the other wishes)
    deviation_w: tuple = (-0.5, 0.5)            # rad/s, more left / right (the other half)
    deviation_time_range: tuple = (2.0, 5.0)    # s, how long the rider keeps one wish
    v_limits: tuple = (-1.0, 2.5)               # m/s, the reference never asks for more (speed limiter)
    w_limits: tuple = (-1.0, 1.0)               # rad/s
    vel_xy_success_threshold: float = 0.5       # as Isaac Lab's velocity command: episode-mean speed error [m/s]
    vel_yaw_success_threshold: float = 0.4      # and turning-rate error [rad/s] below which an episode is a success


# ----------------------------------------------------------------------------------------------------------------------
# What the policy is given
# ----------------------------------------------------------------------------------------------------------------------
def autopilot_obs(env, command_name: str = "reference") -> torch.Tensor:
    """What the autopilot wants: (v_auto [m/s], w_auto [rad/s]); zeros for a robot without autopilot. Shape (num_envs, 2)."""
    return env.command_manager.get_term(command_name).autopilot.clone()


def authority_obs(env, command_name: str = "reference") -> torch.Tensor:
    """The rider's authority (a_v, a_w): how much lean and handlebar count, 0 = switched off. Shape (num_envs, 2)."""
    return env.command_manager.get_term(command_name).authority.clone()