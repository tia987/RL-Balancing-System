"""Articulation config for the two-wheeled self-balancing robot.

Place next to a `data/` folder containing `balance_bot.urdf`:
    src/assets/balance_bot.py
    src/assets/data/balance_bot.urdf

NOTE: field names below follow the Isaac Lab 2.x API. If your version complains
(e.g. `effort_limit_sim` vs `effort_limit`, or the URDF joint-drive fields), check the
"Importing a New Asset" how-to for your version.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

BALANCE_BOT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=os.path.join(_DATA_DIR, "tw_balance.urdf"),
        fix_base=False,  # free-floating base: it has to be able to fall over
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.61),  # axle is 30 cm below base centre, wheel radius 30 cm
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    # actuators={
    #     # @brief: Good for case without torque, instead use JointVelocityActionCfg in env_cfg.py
    #     "wheels": ImplicitActuatorCfg(
    #         joint_names_expr=[".*_wheel_joint"],
    #         effort_limit_sim=50.0,
    #         velocity_limit_sim=50.0,
    #         stiffness=0.0,
    #         damping=20.0,
    #     ),
    # },
    actuators={
        # Velocity drive: wheel torque = damping * (wheel speed target - wheel speed), limited to effort_limit_sim.
        # damping = 144 N.m / 18.5 rad/s = 7.8: the full range of speed targets (+-18.5 rad/s: action scale 10 in
        # env_cfg.py, clip_actions 1.85 in rsl_rl_ppo_cfg.py) maps onto the full range of torque. This is how a DC motor behaves (speed target =
        # voltage; less torque left the faster it spins; full torque only at standstill).
        # Was 80: full torque at a speed error of only 1.8 rad/s (0.18 action units), so normal exploration noise
        # (std 0.5 = 5 rad/s) kept the motors saturated and the policies learned to switch between +144 and -144 N.m.
        # The PID and LQR tasks set damping to 0 for themselves (pure torque drive) and are not affected.
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            effort_limit_sim=144.0, # 6 N·m motor × 24 gear ratio (use ~125 to include gearbox losses)
            velocity_limit_sim=18.5, # 20 km/h / 0.3 m
            stiffness=0.0,
            damping=7.8,
        ),
    },
)
"""Two-wheeled balancing robot (wheels on a soft velocity drive)."""
