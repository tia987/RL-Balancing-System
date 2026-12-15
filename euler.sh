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
RUN_NAME="${RUN_NAME:-2_vmax=4.0}"
DISTILL_AGENT="${DISTILL_AGENT:-rsl_rl_distillation_cfg_entry_point}"

# Train
make train_multi TASK="$TASK" ITERATIONS=4000 NUM_ENVS=1024 TRAIN_VMAX=4.0 RUN_NAME="$RUN_NAME" || exit 1
# make distill_multi TASK="$TASK" DISTILL_ITERATIONS=4000 CHECKPOINT=logs/rsl_rl/twb/1_vmax=4.0/model_3999.pt DISTILL_AGENT="$DISTILL_AGENT" NUM_ENVS=1024 TRAIN_VMAX=4.0 RUN_NAME=2_distill_vmax=4.0 || exit 1

# # Generate arrow videos
for mass in 120; do
    make video_arrow TASK="$TASK" RIDER_MASS="$mass"
done

# Generate terrain videos
for terrain in random_rough slope; do
  make video_terrain TASK="$TASK" AGENT="$DISTILL_AGENT" RIDER_MASS=60 TERRAIN="$terrain" EVAL_SCENARIO=shared
done


RUN_DIR=$(ls -d logs/rsl_rl/twb/*_"$RUN_NAME" | tail -n 1)
CHECKPOINT=$(ls -v "$RUN_DIR"/model_*.pt | tail -n 1)

# Evaluate
make eval_all TASK="$TASK" CHECKPOINT="$CHECKPOINT" EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_all TASK="$TASK" AGENT="$DISTILL_AGENT" CHECKPOINT="$CHECKPOINT" EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_all TASK=Twowheelbalance-Twb-PID CHECKPOINT=logs/rsl_rl/twb/6_PID/model_0.pt EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_all TASK=Twowheelbalance-Twb-LQR CHECKPOINT=logs/rsl_rl/twb/7_LQR/model_0.pt EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_plot EVAL_SCENARIO=slope CSV="logs/rsl_rl/twb/7_LQR logs/rsl_rl/twb/5_RL logs/rsl_rl/twb/6_PID" LABELS="LQR RL PID" TRAINED_KG=40
# make eval_compare RUNS="logs/rsl_rl/twb/week_12/7_LQR logs/rsl_rl/twb/week_14/1_distill_mlp logs/rsl_rl/twb/week_13/5_shared_v2+fall_penalty logs/rsl_rl/twb/week_12/6_PID" LABELS="LQR DIST RL PID" TRAINED_KG=40
