"""LQR baseline task: config/twb/env_cfg_lqr.py  (task "Twowheelbalance-Twb-LQR")

Same environment as the shared-control task and the PID task (Twowheelbalance-Twb-Shared / -PID): chair + mannequin on the
spring-damper hip, rider mass 40-120 kg, the rider leans towards the speed they want, same terrain, commands,
terminations and metrics. Only the drive is replaced: the wheel torques come from the LQR in mdp/lqr_action.py
(gains from a model of chair + rider, mdp/lqr_design.py), the network's output is ignored.

Like the PID, the LQR is given the reference (commands.reference) directly, so the leaning rider is a disturbance for
it; which scenarios compare fairly with the RL policy: see env_cfg_pid.py. By default it also uses the same sensors as the PID; the variant with
the rider information of the RL teacher policy (rider mass + centre-of-mass angle) is one override away:
    EXTRA="env.actions.joint_effort.schedule_on_mass=true env.actions.joint_effort.use_balance_pitch=true"

What the rider task has that the LQR must not get (same as the PID):
  - the joint_vel action term (velocity drive): removed, otherwise two terms drive the wheels
  - wheel damping 80: set to 0, otherwise the wheels brake with 80 N.m per rad/s on top of the LQR torque
"""
import copy

from isaaclab.utils import configclass

from TwoWheelBalance.tasks.twb import mdp
from TwoWheelBalance.tasks.twb.config.twb.env_cfg_shared import TwbSharedEnvCfg


@configclass
class TwbLqrEnvCfg(TwbSharedEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()     # sets the rider robot, rider mass, rider lean event, autopilot, reference, ...
        # one action term only: the LQR on the two wheels (the hip stays the rider's spring-damper)
        self.actions.joint_vel = None
        self.actions.joint_effort = mdp.LQRBalanceActionCfg(
            asset_name="robot", joint_names=[".*_wheel_joint"], command_name="reference"
        )
        # pure torque drive; own copy of the actuator configs so the rider task keeps damping 80
        self.scene.robot.actuators = copy.deepcopy(self.scene.robot.actuators)
        self.scene.robot.actuators["wheels"].damping = 0.0

