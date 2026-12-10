"""Shared control with an autopilot: task "Twowheelbalance-Twb-Shared" (meeting 13).

The Rider task (env_cfg_rider.py: chair + leaning mannequin of 40-120 kg, same terrain, drive, terminations and
penalties) with a second party that tells the chair where to go:

    autopilot   a base trajectory: forward speed v_auto and turning rate w_auto          (commands.autopilot)
    rider       what the person adds: the speed their lean asks for, and the handlebar   (commands.base_velocity)
    reference   v_ref = v_auto + a_v * v_lean,  w_ref = w_auto + a_w * w_handle          (commands.reference)

a_v and a_w say how much lean and handlebar count (0 = switched off: a disturbance, 1 = fully a command). All the
logic is in mdp/shared_control.py, the cases of the meeting are listed there.

What changes against the Rider task, and nothing else:
  - commands   + autopilot, + reference. The rider's turning rate is drawn directly (no heading control: with it the
                 simulated rider would steer back against every curve of the autopilot).
  - policy     + what the autopilot wants (2 values) + the authority (2 values). It still reads the rider's speed
                 wish from the lean and is still not told the reference. Critic only: + the reference.
  - reward     the two tracking terms follow the reference instead of the rider alone (same weights, same widths).
  - curricula  terrain level and rider-mass gate judge the robots against the reference.
With no autopilot and a = (1, 1) the reference is what the Rider task tracks, so every make eval scenario of the
Rider task can be run on this task and means the same.

Put this file next to env_cfg_rider.py:  TwoWheelBalance/src/TwoWheelBalance/tasks/twb/config/twb/env_cfg_shared.py
"""
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from TwoWheelBalance.tasks.twb import mdp

from .env_cfg import CommandsCfg
from .env_cfg_rider import RiderObservationsCfg, TwbRiderEnvCfg

# Fastest speed the reference asks for [m/s], and fastest speed the riders ask for in training. Change it HERE (not
# with TRAIN_VMAX), so that training and make eval use the same limit.
V_MAX = 5.5

# make eval EVAL_SCENARIO=shared / shared_nolean / shared_auto: the same 18 s for every robot.
# Autopilot's base trajectory, (duration [s], speed [m/s], turning [rad/s]):
AUTOPILOT_PROFILE = (
    (6.0, 1.0, 0.0),      # straight
    (4.0, 1.0, 0.4),      # curve to the left
    (4.0, 1.0, -0.4),     # curve to the right
    (4.0, 0.5, 0.0),      # slow zone
)
# What the rider adds on top, (duration [s], extra speed [m/s], extra turning [rad/s]):
RIDER_DEVIATION = (
    (1.0, 0.0, 0.0),
    (2.5, 0.5, 0.0),      # faster on the straight
    (2.5, -0.5, 0.0),     # slower on the straight
    (2.0, 0.0, 0.0),      # the autopilot's left curve alone
    (2.0, 0.0, 0.3),      # more to the left
    (2.0, 0.0, 0.0),      # the autopilot's right curve alone
    (2.0, 0.0, -0.3),     # more to the right
    (1.0, 0.0, 0.0),
    (3.0, 0.6, 0.0),      # faster in the autopilot's slow zone (the two disagree)
)


@configclass
class SharedCommandsCfg(CommandsCfg):
    """base_velocity (the rider, from TwbEnvCfg) + autopilot + reference. `reference` has to stay the last one."""

    # training: driving events of 5-10 s (free driving / slow zone / stop, with ramps), half of them straight
    autopilot = mdp.AutopilotCommandCfg(
        mode="random",
        asset_name="robot",
        resampling_time_range=(5.0, 10.0),
        rel_standing_envs=0.0,
        heading_command=False,
        p_straight=0.5,
        free_speed=(0.6, 1.5),
        slow_speed=(0.2, 0.6),
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.5, 0.5)),
        profile=AUTOPILOT_PROFILE,
    )
    reference = mdp.SharedReferenceCommandCfg(v_limits=(-1.0, V_MAX))


@configclass
class SharedObservationsCfg(RiderObservationsCfg):
    """The Rider task's inputs + what the autopilot wants + how much the rider counts."""

    @configclass
    class PolicyCfg(RiderObservationsCfg.PolicyCfg):
        autopilot = ObsTerm(func=mdp.autopilot_obs, params={"command_name": "reference"})    # v_auto, w_auto
        authority = ObsTerm(func=mdp.authority_obs, params={"command_name": "reference"})    # a_v, a_w

    @configclass
    class IntentCfg(RiderObservationsCfg.IntentCfg):
        reference = ObsTerm(func=mdp.generated_commands, params={"command_name": "reference"})

    policy: PolicyCfg = PolicyCfg()
    intent: IntentCfg = IntentCfg()


@configclass
class TwbSharedEnvCfg(TwbRiderEnvCfg):
    """Chair with a leaning rider body and an autopilot."""

    commands: SharedCommandsCfg = SharedCommandsCfg()
    observations: SharedObservationsCfg = SharedObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()     # the Rider task: robot, rider mass, lean, terrain border, penalties
        # the rider: speeds up to V_MAX, turning rate drawn directly, half of the segments straight
        rider = self.commands.base_velocity
        rider.ranges.lin_vel_x = (-1.0, V_MAX)
        rider.heading_command = False
        rider.p_straight = 0.5
        rider.deviation = RIDER_DEVIATION
        # reward: track the shared reference. Same weights and widths as the Rider task (speed: std 0.25 as in the
        # run of 9 Dec; turning: unchanged)
        self.rewards.track_rider_intent = None
        self.rewards.track_shared_lin_vel = RewTerm(
            func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "reference", "std": 0.25}
        )
        self.rewards.track_ang_vel_z_exp.params["command_name"] = "reference"
        # curricula: a robot that correctly stands still because its rider has no say must not count as a failure
        self.curriculum.terrain_levels.params = {"command_name": "reference"}
        self.curriculum.rider_gate.params["command_name"] = "reference"

