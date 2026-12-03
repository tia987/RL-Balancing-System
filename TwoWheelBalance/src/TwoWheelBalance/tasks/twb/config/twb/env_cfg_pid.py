"""PID baseline task: config/twb/env_cfg_pid.py

Same environment as the standard task (Twowheelbalance-Twb-Twb): same robot, terrain, rider mass, commands,
terminations and metrics. Only the drive is replaced: the wheel torques come from the PID in mdp/pid_action.py,
the policy output is ignored.

Two things the standard task now has (velocity drive) that the PID must not get:
  - the joint_vel action term: removed, otherwise the PID and the velocity term both drive the wheels
    (and the policy gets 4 actions instead of 2, so no standard checkpoint fits)
  - wheel damping 80: set back to 0, otherwise the wheels brake with 80 N.m per rad/s on top of the PID torque
    (a velocity drive with target 0); the PID gains were tuned for pure torque control
"""
from isaaclab.utils import configclass

from TwoWheelBalance.tasks.twb import mdp
from TwoWheelBalance.tasks.twb.config.twb.env_cfg import TwbEnvCfg


@configclass
class TwbPidEnvCfg(TwbEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        # one action term only: the PID (scale/offset are not used by it)
        self.actions.joint_vel = None
        self.actions.joint_effort = mdp.PIDBalanceActionCfg(asset_name="robot", joint_names=[".*_wheel_joint"])
        # pure torque drive, as in the torque task the gains were tuned for
        # (this task's own copy of the robot config: the standard task keeps damping 80)
        self.scene.robot.actuators["wheels"].damping = 0.0

