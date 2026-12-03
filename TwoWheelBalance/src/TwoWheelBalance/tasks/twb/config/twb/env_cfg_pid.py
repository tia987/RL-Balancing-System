"""PID baseline task: config/twb/env_cfg_pid.py

Same environment as the standard task (Twowheelbalance-Twb-Twb): same robot, terrain, rider mass, commands,
terminations and metrics. Only the action term is replaced: the wheel torques come from the PID in
mdp/pid_action.py, the policy output is ignored.
"""
from isaaclab.utils import configclass

from TwoWheelBalance.tasks.twb import mdp
from TwoWheelBalance.tasks.twb.config.twb.env_cfg import TwbEnvCfg


@configclass
class TwbPidEnvCfg(TwbEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        # same joints as the policy's action term; scale/offset are not used by the PID
        self.actions.joint_effort = mdp.PIDBalanceActionCfg(asset_name="robot", joint_names=[".*_wheel_joint"])

