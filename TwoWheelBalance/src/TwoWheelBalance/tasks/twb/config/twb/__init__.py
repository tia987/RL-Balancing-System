# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Twowheelbalance-Twb-Twb",
    entry_point="TwoWheelBalance.tasks.twb.twb_env:TwbEnv",
    # entry_point="isaaclab.envs:ManagerBasedRLEnv", # Old setup without visualizations
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:TwbEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:DistillationRunnerCfg",
    },
)

# Shared-control baseline: rider body on a spring-damper hip joint, leans to drive (see env_cfg_rider.py)
gym.register(
    id="Twowheelbalance-Twb-Rider",
    entry_point="TwoWheelBalance.tasks.twb.twb_env:TwbEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_rider:TwbRiderEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_rider_cfg:PPORunnerRiderCfg",
        # student without rider mass / balance pitch, distilled from a trained teacher (make distill)
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_rider_cfg:DistillationRunnerRiderCfg",
        "rsl_rl_distillation_gru_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_rider_cfg:DistillationRunnerRiderGruCfg",
    },
)

# Shared control: the Rider task + an autopilot. Lean and handlebar are fused with the autopilot's trajectory, how much
# they count is a dial the policy is given (see env_cfg_shared.py, mdp/shared_control.py)
gym.register(
    id="Twowheelbalance-Twb-Shared",
    entry_point="TwoWheelBalance.tasks.twb.twb_env:TwbEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_shared:TwbSharedEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_rider_cfg:PPORunnerRiderCfg",
        "rsl_rl_distillation_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_rider_cfg:DistillationRunnerRiderCfg",
        "rsl_rl_distillation_gru_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_rider_cfg:DistillationRunnerRiderGruCfg",
    },
)

# PID baseline: same chair + rider body as Twb-Rider, wheels driven by a PID that is given the velocity command
# (the rider's intention) directly. The runner config is only needed so that `isaaclab play` can load a
# (dummy) checkpoint; the PID ignores the network's output.
gym.register(
    id="Twowheelbalance-Twb-PID",
    entry_point="TwoWheelBalance.tasks.twb.twb_env:TwbEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_pid:TwbPidEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_rider_cfg:PPORunnerRiderCfg",
    },
)


# LQR baseline: same chair + rider body and the same command as the PID task; gains from a model of chair + rider
# (mdp/lqr_design.py). Like the PID it needs a (dummy) checkpoint for `isaaclab play`, whose output it ignores.
gym.register(
    id="Twowheelbalance-Twb-LQR",
    entry_point="TwoWheelBalance.tasks.twb.twb_env:TwbEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg_lqr:TwbLqrEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_rider_cfg:PPORunnerRiderCfg",
    },
)

