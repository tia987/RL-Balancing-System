#!/bin/bash
#SBATCH --job-name=RSL26            # Job name    (default: sbatch)
#SBATCH --output=rsl.out            # Output file (default: slurm-%j.out)
#SBATCH --error=rsl.err             # Error file  (default: slurm-%j.out)
#SBATCH --nodes=1                   # Number of nodes
#SBATCH --ntasks=16                 # Number of tasks
#SBATCH --ntasks-per-node=16        # Number of tasks per node
#SBATCH --gpus-per-node=4
#SBATCH --mem-per-cpu=2G            # Memory per CPU
#SBATCH --time=24:00:00             # Wall clock time limit
#SBATCH --mail-type=END,FAIL        # Send an email when job ends

# Load some modules
module load stack/2025-06 gcc/12.2.0 eth_proxy
module list

export UV_NO_CONFIG=1
export OMNI_KIT_ACCEPT_EULA=YES

# Load environment
source env.sh

# General configuration
TASK="Twowheelbalance-Twb-Shared"
RUN_NAME="${RUN_NAME:-5_shared_v2+fall_penalty}"
DISTILL_AGENT="${DISTILL_AGENT:-rsl_rl_distillation_cfg_entry_point}"

# Train
# make train_multi TASK="$TASK" ITERATIONS=4000 NUM_ENVS=1024 TRAIN_VMAX=2.5 RUN_NAME="$RUN_NAME" || exit 1
make distill_multi TASK="$TASK" CHECKPOINT=logs/rsl_rl/twb/2026-12-11_12-43-34_5_shared_v2+fall_penalty/model_3999.pt DISTILL_AGENT="$DISTILL_AGENT" NUM_ENVS=4096 TRAIN_VMAX=2.5 RUN_NAME=7_distill_mlp || exit 1

# # Generate arrow videos
# for mass in 40 80 120; do
#     make video_arrow TASK="$TASK" RIDER_MASS="$mass"
# done

# Generate terrain videos
# for terrain in flat random_rough slope; do
for terrain in flat random_rough slope; do
  make video_terrain TASK="$TASK" RIDER_MASS=60 TERRAIN="$terrain" EVAL_SCENARIO=turn
  make video_terrain TASK="$TASK" RIDER_MASS=60 TERRAIN="$terrain" EVAL_SCENARIO=rider_moving
  make video_terrain TASK="$TASK" RIDER_MASS=60 TERRAIN="$terrain" EVAL_SCENARIO=flat
  make video_terrain TASK="$TASK" RIDER_MASS=60 TERRAIN="$terrain" EVAL_SCENARIO=shared
done


RUN_DIR=$(ls -d logs/rsl_rl/twb/*_"$RUN_NAME" | tail -n 1)
CHECKPOINT=$(ls -v "$RUN_DIR"/model_*.pt | tail -n 1)

# Evaluate
make eval_all TASK="$TASK" CHECKPOINT="$CHECKPOINT" EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_all TASK=Twowheelbalance-Twb-PID   CHECKPOINT=logs/rsl_rl/twb/6_PID/model_0.pt EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_all TASK=Twowheelbalance-Twb-LQR   CHECKPOINT=logs/rsl_rl/twb/7_LQR/model_0.pt EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_plot EVAL_SCENARIO=slope CSV="logs/rsl_rl/twb/7_LQR logs/rsl_rl/twb/5_RL logs/rsl_rl/twb/6_PID" LABELS="LQR RL PID" TRAINED_KG=40
