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
                 simulated rider would steer back against every curve of the autopilot). With an autopilot the rider
                 deviates from it now and then instead of asking for any speed; without one, the rider always has
                 full say (mdp/shared_control.py).
  - policy     + what the autopilot wants (2 values) + the authority (2 values). It still reads the rider's speed
                 wish from the lean and is still not told the reference. Critic only: + the reference.
  - reward     the two tracking terms follow the reference instead of the rider alone (same weights, same widths).
  - curricula  learning-progress curriculum (mdp/lp_curriculum.py) instead of terrain levels and rider-mass gate: each
                 robot gets a rider speed bin x terrain cell, more often where the policy is improving. Riders are
                 40-120 kg from the start (gate kept at 120 kg) and never ask to stand still. make eval and the
                 videos run without it (they set their own terrain, speeds and masses).
With no autopilot and a = (1, 1) the reference is what the Rider task tracks, so every make eval scenario of the
Rider task can be run on this task and means the same.

Put this file next to env_cfg_rider.py:  TwoWheelBalance/src/TwoWheelBalance/tasks/twb/config/twb/env_cfg_shared.py
"""
import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from TwoWheelBalance.tasks.twb import mdp
from TwoWheelBalance.tasks.twb.mdp.lp_curriculum import lp_curriculum, lp_curriculum_update

from .env_cfg import CommandsCfg
from .env_cfg_rider import RiderObservationsCfg, TwbRiderEnvCfg

# Fastest speed the reference asks for [m/s], and fastest speed the riders ask for in training. Change it HERE (not
# with TRAIN_VMAX), so that training and make eval use the same limit.
V_MAX = 4.0

# ----------------------------------------------------------------------------------------------------------------------
# make eval EVAL_SCENARIO=shared / shared_nolean / shared_auto: four fixed tracks of 18 s, driven in the SAME run
# (robot i follows track i mod 4, so 64 of the 256 robots per track). Fixed on purpose: every robot of a track gets the
# same inputs, so the mean commanded-vs-reached curve means something, and two runs can be compared track by track.
# Each track: (name, autopilot segments, rider segments); a segment is (duration [s], speed [m/s], turning [rad/s]).
# Order matters for the video only: the camera follows the LAST of the 32 robots, i.e. the last track ("curves").
# The rider's segments are what the rider ADDS to the autopilot (0 = agrees). Speeds stay inside the training range.
# Training does not use these: there both parties are random (autopilot: driving events, rider: mdp/shared_control.py).
# ----------------------------------------------------------------------------------------------------------------------
def slalom(seconds: float, speed: float, amplitude: float, period: float, step: float = 0.1) -> tuple:
    """Autopilot segments of a slalom: constant speed, turning rate amplitude * sin(2 pi t / period), in steps of 0.1 s."""
    return tuple((step, speed, round(amplitude * math.sin(2.0 * math.pi * (k + 0.5) * step / period), 3))
                 for k in range(round(seconds / step)))


TRACKS = (
    ("rider agrees",                            # the rider adds nothing: the same in all three scenarios
     ((4.0, 0.6, 0.0), (5.0, 1.5, 0.0), (4.0, 1.5, 0.3), (5.0, 0.8, -0.3)),
     ((18.0, 0.0, 0.0),)),
    ("slalom",                                  # 1.2 m/s, weaving left and right every 6 s
     ((2.0, 1.2, 0.0),) + slalom(16.0, 1.2, 0.5, 6.0),
     ((8.0, 0.0, 0.0),
      (3.0, 0.5, 0.0),                          # faster through the slalom
      (2.0, 0.0, 0.0),
      (3.0, 0.0, 0.3),                          # pulls to the left while weaving
      (2.0, 0.0, 0.0))),
    ("stop and go",                             # drive, stop, drive, stop
     ((5.0, 1.2, 0.0), (4.0, 0.0, 0.0), (5.0, 1.0, 0.0), (4.0, 0.0, 0.0)),
     ((6.0, 0.0, 0.0),
      (3.0, 0.6, 0.0),                          # wants to keep going while the autopilot stands
      (2.0, 0.0, 0.0),
      (2.5, -0.8, 0.0),                         # wants to stop before the autopilot does
      (4.5, 0.0, 0.0))),
    ("curves",                                  # straight, left curve, right curve, slow zone
     ((6.0, 1.0, 0.0), (4.0, 1.0, 0.4), (4.0, 1.0, -0.4), (4.0, 0.5, 0.0)),
     ((1.0, 0.0, 0.0),
      (2.5, 0.5, 0.0),                          # faster on the straight
      (2.5, -0.5, 0.0),                         # slower on the straight
      (2.0, 0.0, 0.0), (2.0, 0.0, 0.3),         # the left curve alone, then more to the left
      (2.0, 0.0, 0.0), (2.0, 0.0, -0.3),        # the right curve alone, then more to the right
      (1.0, 0.0, 0.0),
      (3.0, 0.6, 0.0))),                        # faster in the slow zone: rider and autopilot disagree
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
        profile=tuple(track[1] for track in TRACKS),      # make eval only (mode profile)
        track_names=tuple(track[0] for track in TRACKS),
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
        rider.ranges.heading = None                       # no heading control (silences Isaac Lab's warning)
        rider.deviation = tuple(track[2] for track in TRACKS)      # make eval only (mode deviation)
        # reward: track the shared reference. Same weights and widths as the Rider task (speed: std 0.25 as in the
        # run of 9 Dec; turning: unchanged)
        self.rewards.track_rider_intent = None
        self.rewards.track_shared_lin_vel = RewTerm(
            func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "reference", "std": 0.25}
        )
        self.rewards.track_ang_vel_z_exp.params["command_name"] = "reference"
        # curricula: the learning-progress curriculum (mdp/lp_curriculum.py) chooses speed and terrain for every robot,
        # so the distance-based terrain levels are off, the rider-mass gate stays at 120 kg (riders of 40-120 kg from
        # the first iteration; the term is kept because make eval and the videos set it) and riders do not stand still
        # (a robot asked for 0 m/s would count for its speed bin)
        self.curriculum.terrain_levels = None
        self.curriculum.rider_gate.params["command_name"] = "reference"
        self.curriculum.rider_gate.params["start_kg"] = 120.0
        rider.rel_standing_envs = 0.0
        self.curriculum.lp = CurrTerm(
            func=lp_curriculum,
            params={
                "enabled": True,                  # False: robots keep their start tile, speeds uniform -1 .. V_MAX
                "command_name": "reference",      # tracked command; robots with an autopilot are not counted
                "speed_bin": 0.5,                 # m/s per forward speed bin, up to V_MAX (backwards: one bin)
                "level_groups": 2,                # rows 0-4 and 5-9 of random_rough and slope (flat: one group)
                "update_iters": 50,               # new measurement + new probabilities every 50 PPO iterations
                "min_episodes": 20,               # episodes per measurement of a cell (all GPUs together)
                "beta": 0.1,                      # softmax temperature [reward per second]; 0.2 = less focused
                "epsilon": 0.1,                   # share of the robots spread evenly over all cells
            },
        )
        # every step on every GPU (all GPUs share one curriculum): every update_iters iterations measure the cells
        self.events.lp_update = EventTerm(func=lp_curriculum_update, mode="interval", interval_range_s=(0.0, 0.0),
                                          is_global_time=True)
