"""Rider model for the rider task (Twowheelbalance-Twb-Rider): what the person wants vs. what the body does.

The robot has an extra link "rider" (the person's upper body) on a hip joint that behaves like a spring-damper
(assets/tw_balance_rider.py). Every policy step rider_body_step sets the hip target:

    hip target = intended lean + slow drift (sway) + sudden posture changes (pulses)

 - intended lean = lean_for_speed(wanted speed): lean_max at speed_full (5.55 m/s = 20 km/h, the wheel limit),
   reached with a lag lean_tau. lean_shape = 0.5 (default) is a curve: more lean per m/s at low speed, so posture
   changes near standstill ask for almost nothing; lean_shape = 1.0 is a straight line (lean_max / speed_full rad
   per m/s). The old rule "0.26 rad per m/s" is speed_full = 0.35 / 0.26 = 1.35 m/s with lean_shape = 1.0.
   speed_full can be a range: every rider then has their own "style" (same lean != same speed).
 - sway   : slow random drift of the posture (Ornstein-Uhlenbeck), NOT a command.
 - pulses : sudden posture changes (looking around, reaching for something) of +-pulse_amp rad for pulse_dur s,
            on average pulse_rate times per second, NOT a command.
 - on top of that the spring-damper hip swings by itself when the chair accelerates (physics, nothing to add).

The policy only sees the measured hip angle (rider_lean_obs) and the joystick (joystick_command).
Shared control, step 1 (intent vs noise): the reward tracks only the INTENDED speed (track_rider_intent_exp),
so the policy has to learn to ignore sway, pulses and the passive swing.
Shared control, step 2 (intent vs autonomy): with safe_limit=True the reward tracks
min(intended speed, safe speed), where the safe speed drops when the wheel motors run close to their torque limit
(like the "pushback" of self-balancing vehicles). The chair then overrules the rider on purpose.

Put this file in  TwoWheelBalance/src/TwoWheelBalance/tasks/twb/mdp/rider_body.py  (replaces the old one).
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def _t(x):
    """Isaac Lab 3.0 data fields are proxy arrays with a .torch view."""
    return x.torch if hasattr(x, "torch") else x


def _range(x) -> tuple[float, float]:
    """Accept a number or a (low, high) pair."""
    return (float(x), float(x)) if isinstance(x, (int, float)) else (float(x[0]), float(x[1]))


def lean_for_speed(v: torch.Tensor, lean_max: float, speed_full, shape: float) -> torch.Tensor:
    """Lean [rad] with which the rider asks for speed v [m/s]: lean_max * sign(v) * (|v| / speed_full) ** shape.

    Faster than speed_full is not possible: the lean stays at lean_max. speed_full: number or one value per robot.
    """
    x = (v.abs() / speed_full).clamp(max=1.0)
    return torch.sign(v) * lean_max * x**shape


def speed_for_lean(lean: torch.Tensor, lean_max: float, speed_full, shape: float) -> torch.Tensor:
    """Inverse of lean_for_speed: the speed [m/s] that a lean asks for."""
    x = (lean.abs() / lean_max).clamp(max=1.0)
    return torch.sign(lean) * speed_full * x ** (1.0 / shape)


# ----------------------------------------------------------------------------------------------------------------------
# The simulated person
# ----------------------------------------------------------------------------------------------------------------------
def rider_body_step(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="rider_joint"),
    command_name: str = "base_velocity",
    speed_full: float | tuple[float, float] = 5.55,      # m/s asked for with the full lean (5.55 = 20 km/h); range = per rider
    lean_max: float = 0.35,                              # rad, the rider never aims further than this (lean at speed_full)
    lean_shape: float = 0.5,                             # 0.5 = curve (more lean per m/s at low speed), 1.0 = straight line
    lean_tau: tuple[float, float] = (0.25, 0.6),         # s, how quickly the rider changes the lean (random per rider)
    sway: float = 0.0,                                   # rad, slow random drift that is NOT a command (0 = off)
    sway_tau: float = 1.0,                               # s, how slowly that drift changes
    pulse_rate: float = 0.0,                             # sudden posture changes per second (0 = off; 0.1 = one per 10 s)
    pulse_amp: float = 0.1,                              # rad, largest size of a sudden posture change (+-)
    pulse_dur: tuple[float, float] = (0.5, 2.0),         # s, how long it lasts
    pulse_tau: float = 0.15,                             # s, how fast the body moves into / out of it
):
    """Interval event (interval_range_s=(0, 0) -> every policy step, all robots): set the rider's hip-joint target."""
    asset = env.scene[asset_cfg.name]
    n, dev, dt = env.num_envs, env.device, env.step_dt
    full_lo, full_hi = _range(speed_full)
    if not hasattr(env, "rider_lean_target"):
        env.rider_lean_target = torch.zeros(n, device=dev)     # INTENDED lean only [rad]
        env._rider_tau = torch.empty(n, device=dev).uniform_(*lean_tau)
        env._rider_speed_full = torch.empty(n, device=dev).uniform_(full_lo, full_hi)
        env._rider_lean_max, env._rider_lean_shape = float(lean_max), float(lean_shape)   # for rider_intent_speed
        env._rider_sway = torch.zeros(n, device=dev)
        env._rider_pulse = torch.zeros(n, device=dev)          # current offset from a sudden posture change [rad]
        env._rider_pulse_aim = torch.zeros(n, device=dev)
        env._rider_pulse_left = torch.zeros(n, device=dev)     # s until the current posture change ends
        env._rider_pulse_next = torch.zeros(n, device=dev)     # s until the next one starts
        env._rider_pulse_next.exponential_(max(pulse_rate, 1e-6))

    # robots reset in this step: a new rider (new style and reaction time), sitting upright
    new = env.episode_length_buf == 0
    if new.any():
        k = int(new.sum())
        env.rider_lean_target[new] = 0.0
        env._rider_sway[new] = 0.0
        env._rider_pulse[new] = 0.0
        env._rider_pulse_left[new] = 0.0
        env._rider_tau[new] = torch.empty(k, device=dev).uniform_(*lean_tau)
        env._rider_speed_full[new] = torch.empty(k, device=dev).uniform_(full_lo, full_hi)
        env._rider_pulse_next[new] = torch.empty(k, device=dev).exponential_(max(pulse_rate, 1e-6))

    # 1) intended lean: towards the lean that belongs to the speed the rider wants, with the rider's own lag
    wanted = env.command_manager.get_command(command_name)[:, 0]
    aim = lean_for_speed(wanted, lean_max, env._rider_speed_full, lean_shape)
    env.rider_lean_target += (aim - env.rider_lean_target) * (dt / env._rider_tau).clamp(max=1.0)
    target = env.rider_lean_target

    # 2) slow drift of the posture (Ornstein-Uhlenbeck with standard deviation `sway`)
    if sway > 0.0:
        a = dt / sway_tau
        env._rider_sway += -a * env._rider_sway + sway * (2.0 * a) ** 0.5 * torch.randn(n, device=dev)
        target = target + env._rider_sway

    # 3) sudden posture changes: start at random times, hold for pulse_dur, move in/out smoothly
    if pulse_rate > 0.0:
        idle = env._rider_pulse_left <= 0.0
        env._rider_pulse_next -= dt * idle.float()                 # the clock only runs between two posture changes
        start = idle & (env._rider_pulse_next <= 0.0)
        if start.any():
            k = int(start.sum())
            env._rider_pulse_aim[start] = torch.empty(k, device=dev).uniform_(-pulse_amp, pulse_amp)
            env._rider_pulse_left[start] = torch.empty(k, device=dev).uniform_(*pulse_dur)
            env._rider_pulse_next[start] = torch.empty(k, device=dev).exponential_(pulse_rate)
        active = env._rider_pulse_left > 0.0
        env._rider_pulse_left = (env._rider_pulse_left - dt).clamp(min=0.0)
        goal = torch.where(active, env._rider_pulse_aim, torch.zeros_like(env._rider_pulse_aim))
        env._rider_pulse += (goal - env._rider_pulse) * min(dt / pulse_tau, 1.0)
        target = target + env._rider_pulse

    asset.set_joint_position_target_index(target=target.unsqueeze(1), joint_ids=asset_cfg.joint_ids)


def rider_intent_speed(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Forward speed [m/s] the rider is expressing right now with their INTENDED lean (no sway, no pulses).

    It follows the command with the rider's own lag and saturates where the lean is clamped (lean_max), so the
    reward never asks for something the rider has not shown yet. Before the first rider_body_step: the command.
    """
    if not hasattr(env, "rider_lean_target"):
        return env.command_manager.get_command(command_name)[:, 0]
    return speed_for_lean(env.rider_lean_target, env._rider_lean_max, env._rider_speed_full, env._rider_lean_shape)


# ----------------------------------------------------------------------------------------------------------------------
# The autonomous side (shared control, step 2): how much speed is safe right now
# ----------------------------------------------------------------------------------------------------------------------
def _torque_load(env, tau_max: float = 144.0, avg_s: float = 0.5) -> torch.Tensor:
    """Wheel torque as a fraction of the motor limit, averaged over the last avg_s seconds. Updated once per step."""
    if getattr(env, "_rider_load_step", -1) != env.common_step_counter:
        env._rider_load_step = env.common_step_counter
        robot = env.scene["robot"]
        if not hasattr(env, "_rider_wheel_ids"):
            env._rider_wheel_ids = [int(j) for j in robot.find_joints(".*_wheel_joint")[0]]
        tau = _t(robot.data.applied_torque)[:, env._rider_wheel_ids].abs().mean(1) / tau_max
        if not hasattr(env, "_rider_load"):
            env._rider_load = tau.clone()
        env._rider_load += (tau - env._rider_load) * min(env.step_dt / avg_s, 1.0)
        env._rider_load[env.episode_length_buf == 0] = 0.0
    return env._rider_load


def safe_speed(env, v_max: float = 2.0, sat_start: float = 0.6, sat_full: float = 0.9, tau_max: float = 144.0) -> torch.Tensor:
    """Fastest speed [m/s] that is safe right now: v_max while the motors use less than sat_start of their torque
    limit, going down to 0 at sat_full. Measurable on the real chair (motor currents)."""
    load = _torque_load(env, tau_max)
    return v_max * (1.0 - ((load - sat_start) / (sat_full - sat_start)).clamp(0.0, 1.0))


# ----------------------------------------------------------------------------------------------------------------------
# Reward and observation
# ----------------------------------------------------------------------------------------------------------------------
def track_rider_intent_exp(
    env,
    std: float,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    safe_limit: bool = False,
    v_max: float = 2.0,
    sat_start: float = 0.6,
    sat_full: float = 0.9,
) -> torch.Tensor:
    """Replaces track_lin_vel_xy_exp in the rider task: exp(-((v_ref - vx)^2 + vy^2) / std^2).

    safe_limit=False (step 1): v_ref = the speed the rider intends right now (rider_intent_speed).
    safe_limit=True  (step 2): v_ref = sign(intent) * min(|intent|, safe_speed): the chair slows the rider down when
                               its motors get close to their limit, even if the rider keeps leaning.
    """
    v = _t(env.scene[asset_cfg.name].data.root_lin_vel_b)
    v_ref = rider_intent_speed(env, command_name)
    if safe_limit:
        v_ref = torch.sign(v_ref) * torch.minimum(v_ref.abs(), safe_speed(env, v_max, sat_start, sat_full))
    env.rider_v_ref = v_ref                                       # kept for the overlay / evaluation
    err = torch.square(v_ref - v[:, 0]) + torch.square(v[:, 1])
    return torch.exp(-err / std**2)


def rider_torque_load_obs(env, tau_max: float = 144.0) -> torch.Tensor:
    """Policy input for step 2: averaged wheel torque / motor limit (0..1), so the policy can see why it is limited."""
    return _torque_load(env, tau_max).unsqueeze(1)


def rider_lean_obs(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="rider_joint")) -> torch.Tensor:
    """Measured lean angle of the rider's upper body relative to the seat [rad] (e.g. from a backrest / torso sensor).

    Positive = leaning forward. This is intent + drift + posture changes + passive swing: the policy cannot see the parts.
    Shape (num_envs, 1).
    """
    asset = env.scene[asset_cfg.name]
    return _t(asset.data.joint_pos)[:, asset_cfg.joint_ids].reshape(env.num_envs, -1)[:, :1]


def joystick_command(env, command_name: str = "base_velocity") -> torch.Tensor:
    """Only the steering part (yaw rate) of the velocity command: what the handlebar / joystick gives the policy."""
    return env.command_manager.get_command(command_name)[:, 2:3]

