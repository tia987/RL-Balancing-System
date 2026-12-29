"""PID baseline task: config/twb/env_cfg_pid.py  (task "Twowheelbalance-Twb-PID")

Same environment as the shared-control task (Twowheelbalance-Twb-Shared): chair + mannequin on the spring-damper hip,
rider mass 40-120 kg on the rider links, the rider leans towards the speed they want, same terrain, commands,
terminations and metrics. Only the drive is replaced: the wheel torques come from the PID in mdp/pid_action.py,
the network's output is ignored.

The PID is given the reference (commands.reference) directly, so the leaning rider is only a disturbance for it:
  - scenarios without an autopilot (flat, rough, slope, ...): reference = the speed the rider wants. The RL policy is not
    told that speed and has to read it from the lean, so only the falls compare fairly there, not the speed error.
  - shared_auto (autopilot only): reference = the autopilot's speed and turning rate, which the RL policy is given too.
    Every controller gets the same command there: the fair comparison of the speed error.

What the rider task has that the PID must not get:
  - the joint_vel action term (velocity drive): removed, otherwise the PID and the velocity term both drive the wheels
  - wheel damping 80: set to 0, otherwise the wheels brake with 80 N.m per rad/s on top of the PID torque
    (a velocity drive with target 0); the PID gains were tuned for pure torque control
"""
import copy

from isaaclab.utils import configclass

from TwoWheelBalance.tasks.twb import mdp
from TwoWheelBalance.tasks.twb.config.twb.env_cfg_shared import TwbSharedEnvCfg


@configclass
class TwbPidEnvCfg(TwbSharedEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()     # sets the rider robot, rider mass, rider lean event, autopilot, reference, ...
        # one action term only: the PID on the two wheels (the hip stays the rider's spring-damper)
        self.actions.joint_vel = None
        self.actions.joint_effort = mdp.PIDBalanceActionCfg(
            asset_name="robot", joint_names=[".*_wheel_joint"], command_name="reference"
        )
        # pure torque drive; own copy of the actuator configs so the rider task keeps damping 80
        self.scene.robot.actuators = copy.deepcopy(self.scene.robot.actuators)
        self.scene.robot.actuators["wheels"].damping = 0.0

