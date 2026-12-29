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
VMAX=4.0
TEACHER_NAME="${TEACHER_NAME:-2_vmax=4.0}"
STUDENT_NAME="${STUDENT_NAME:-3_distill_gru_vmax=4.0}"
DISTILL_AGENT="${DISTILL_AGENT:-rsl_rl_distillation_gru_cfg_entry_point}"

# newest run folder with this name, and its last checkpoint
latest_run()   { ls -d logs/rsl_rl/twb/*_"$1" 2>/dev/null | tail -n 1; }
latest_model() { ls -v "$1"/model_*.pt 2>/dev/null | tail -n 1; }

# Teacher
make train_multi TASK="$TASK" ITERATIONS=4000 NUM_ENVS=1024 TRAIN_VMAX="$VMAX" RUN_NAME="$TEACHER_NAME" || exit 1
TEACHER=$(latest_model "$(latest_run "$TEACHER_NAME")")
[ -n "$TEACHER" ] || { echo "no checkpoint of the teacher $TEACHER_NAME"; exit 1; }
echo "teacher: $TEACHER"

# Distillation
make distill_multi TASK="$TASK" CHECKPOINT="$TEACHER" DISTILL_AGENT="$DISTILL_AGENT" DISTILL_ITERATIONS=4000 NUM_ENVS=1024 \
  TRAIN_VMAX="$VMAX" RUN_NAME="$STUDENT_NAME" || exit 1
STUDENT=$(latest_model "$(latest_run "$STUDENT_NAME")")
[ -n "$STUDENT" ] || { echo "no checkpoint of the student $STUDENT_NAME"; exit 1; }
echo "student: $STUDENT"

# Videos
for mass in 90 120; do
  make video_arrow TASK="$TASK" AGENT="$DISTILL_AGENT" CHECKPOINT="$STUDENT" RIDER_MASS="$mass"
done
for terrain in random_rough slope; do
  make video_terrain TASK="$TASK" AGENT="$DISTILL_AGENT" CHECKPOINT="$STUDENT" RIDER_MASS=60 TERRAIN="$terrain" EVAL_SCENARIO=shared
done

# Evaluation, first student then teacher
make eval_all TASK="$TASK" CHECKPOINT="$STUDENT" EVAL_MASS_LO=40 TRAINED_KG=40 AGENT="$DISTILL_AGENT"
make eval_all TASK="$TASK" CHECKPOINT="$TEACHER" EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_all TASK=Twowheelbalance-Twb-PID CHECKPOINT=logs/rsl_rl/twb/6_PID/model_0.pt EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_all TASK=Twowheelbalance-Twb-LQR CHECKPOINT=logs/rsl_rl/twb/7_LQR/model_0.pt EVAL_MASS_LO=40 TRAINED_KG=40
# make eval_plot EVAL_SCENARIO=slope CSV="logs/rsl_rl/twb/7_LQR logs/rsl_rl/twb/5_RL logs/rsl_rl/twb/6_PID" LABELS="LQR RL PID" TRAINED_KG=40
# make eval_compare RUNS="logs/rsl_rl/twb/week_14/6_curriculum_distill_gru_vmax=4.0 logs/rsl_rl/twb/week_14/5_curriculum_vmax=4.0 logs/rsl_rl/twb/week_12/6_PID logs/rsl_rl/twb/week_12/7_LQR" LABELS="STUD TEACH PID LQR" TRAINED_KG=40
