"""Distillation for the rider task (Twb-Rider): agents/rsl_rl_distillation_rider_cfg.py

teacher  the trained PPO actor. It sees the "policy" group (what the chair measures) + the "privileged" group
         (rider mass and centre-of-mass angle, which the real chair does not measure). Loaded from the PPO checkpoint
         given with --checkpoint; RSL-RL takes the checkpoint's actor and loads it STRICTLY, so `teacher` below must be
         exactly PPORunnerRiderCfg.actor (layers, activation, input normalisation, distribution).
student  only the "policy" group. While distilling, the student drives the robots (with a little action noise, so it
         also visits the states its own mistakes lead to) and the teacher labels every step with what it would do;
         the student learns to output the teacher's action (mean squared error, "Loss/behavior" in TensorBoard).

Two students:
  DistillationRunnerRiderCfg      MLP (same size as the teacher). It sees one moment only, so it cannot know the
                                  rider's mass: it learns an average over riders. Start here, it shows the gap.
  DistillationRunnerRiderGruCfg   GRU memory + MLP. It can infer the rider (mass, balance point) from how the chair
                                  has responded over the last steps. GRU rather than LSTM: RSL-RL exports GRUs to
                                  TorchScript / ONNX.
Use them with  --agent rsl_rl_distillation_cfg_entry_point  or  --agent rsl_rl_distillation_gru_cfg_entry_point
(make distill / make eval AGENT=...).
"""
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg, RslRlRNNModelCfg


@configclass
class DistillationRunnerRiderCfg(RslRlDistillationRunnerCfg):
    clip_actions = 1.85                 # same as PPORunnerCfg: the environment must see the same action range
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    experiment_name = "twb"
    run_name = "distill"
    obs_groups = {"student": ["policy"], "teacher": ["policy", "privileged"]}
    # MUST match PPORunnerRiderCfg.actor (strict loading of the teacher's weights and input normaliser)
    teacher = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),   # replaced by the loaded value
    )
    student = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=True,
        # action noise while the student drives during distillation; the loss only trains the mean, so this stays
        # fixed: large enough to visit off-teacher states, small enough not to shake the chair
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=16,             # optimizer step every 16 time steps; 2 epochs x 24 steps = 48 is a multiple
        max_grad_norm=1.0,
        loss_type="mse",
    )


@configclass
class DistillationRunnerRiderGruCfg(DistillationRunnerRiderCfg):
    run_name = "distill_gru"
    student = RslRlRNNModelCfg(
        rnn_type="gru",
        rnn_hidden_dim=128,
        rnn_num_layers=1,
        hidden_dims=[128, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlRNNModelCfg.GaussianDistributionCfg(init_std=0.2),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=5.0e-4,
        gradient_length=24,             # back-propagation through the last 24 steps (0.4 s) of memory
        max_grad_norm=1.0,
        loss_type="mse",
    )
