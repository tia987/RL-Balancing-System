#!/bin/bash
#SBATCH --job-name=RSL26_eval       # Evaluations for the report: NO training, 1 GPU, about 2.5 h
#SBATCH --output=rsl_eval.out
#SBATCH --error=rsl_eval.err
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=06:00:00
#SBATCH --mail-type=END,FAIL

# Load some modules
module load stack/2025-06 gcc/12.2.0 eth_proxy
module list

export UV_NO_CONFIG=1
export OMNI_KIT_ACCEPT_EULA=YES

# Load environment
source env.sh

# CHECK THESE TWO: the folders of the 2.5 m/s teacher and of its MLP student on Euler (they hold the model_*.pt)
TEACHER_RUN="${TEACHER_RUN:-logs/rsl_rl/twb/week_13/5_shared_v2+fall_penalty}"
STUDENT_RUN="${STUDENT_RUN:-logs/rsl_rl/twb/week_14/1_distill_mlp}"
OUT=logs/rsl_rl/twb/week_15                    # new PID and LQR results: $OUT/PID and $OUT/LQR

latest_model() { ls -v "$1"/model_*.pt 2>/dev/null | tail -n 1; }
TEACHER=$(latest_model "$TEACHER_RUN")
STUDENT=$(latest_model "$STUDENT_RUN")
[ -n "$TEACHER" ] || { echo "no model_*.pt in $TEACHER_RUN"; exit 1; }
[ -n "$STUDENT" ] || { echo "no model_*.pt in $STUDENT_RUN"; exit 1; }
echo "teacher: $TEACHER"; echo "student: $STUDENT"

# 1) student following the autopilot: again, now with the chair pitch in the trace
make eval TASK=Twowheelbalance-Twb-Shared EVAL_SCENARIO=shared_auto CHECKPOINT="$STUDENT" \
  AGENT=rsl_rl_distillation_cfg_entry_point EVAL_MASS_LO=40 TRAINED_KG=40

# 2) PID and LQR, same rider and same scenarios as the policies. isaaclab play wants a checkpoint to load: the teacher's
#    fits, its output is ignored.
for c in PID LQR; do
  mkdir -p "$OUT/$c" && cp "$TEACHER" "$OUT/$c/model_0.pt"
  for s in shared_auto rough slope flat turn; do
    make eval TASK=Twowheelbalance-Twb-$c EVAL_SCENARIO=$s CHECKPOINT="$OUT/$c/model_0.pt" EVAL_MASS_LO=40 TRAINED_KG=40 \
      || echo "[euler_eval] $c $s failed, continuing"
  done
done

# 3) the figures of the report (runs without CSVs are listed and left out)
python3 TwoWheelBalance/src/TwoWheelBalance/evaluation/report_figures.py logs/rsl_rl/twb --out report_figures
