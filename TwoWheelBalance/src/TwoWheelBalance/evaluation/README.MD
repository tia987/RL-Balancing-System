# Evaluation

in Makefile can find `make eval_plots` to plot, otherwise `make eval` plots automatically a file with the 

**How to read it:** 

    you want flat lines across the masses. Green "no robot fell" text in the falls panel and points under the red line are good. A curve that climbs with mass shows where the policy starts to struggle.
**Extra options:**
    
    make eval_plot replots the newest CSV.
    make eval_plot CSV="rl/eval_….csv pid/eval_….csv" LABELS="RL PID" puts two runs on the same axes. That's how to compare RL and PID.
    TRAINED_KG=40 greys out the rider masses the rider policy never saw in training.

`make eval` already writes a file, `eval_<date>.csv` in the run folder, with one row per robot. I read the code on your `joint_vel` branch (the `eval` target in the Makefile plus the `TWB_EVAL` part of `twb_env.py`). Here is what it does, how it differs from TensorBoard, and what I'd build instead.

## How `make eval` works now

1. **It runs `isaaclab play`, not training:** 256 robots, headless, with the trained policy's mean action and no exploration noise.
2. **The Makefile pins the conditions:** flat ground only, terrain curriculum off. Every robot gets one constant command (`CMD_VX`, no turning, no standing robots), with no observation noise and rider masses spread evenly from `EVAL_MASS_LO` to 120 kg.
3. **`TwbEnv` measures every robot at every step.** It only counts samples once the command has been constant for 4 s (`TWB_EVAL_WARMUP`). It accumulates speed, speed and yaw-rate error, mean pitch and its spread, mean |torque|, torque sign changes per second, and falls.
4. **After 1100 steps (~18 s)** it prints a table (all robots, then per 20 kg rider group, plus how much the speed error correlates with the CoM offset and the lean) and writes the CSV.

## How it differs from TensorBoard

| | TensorBoard (training) | `make eval` |
|---|---|---|
| Policy | changing every iteration, with exploration noise | final checkpoint, no noise |
| Conditions | everything mixed: random commands, turning, standing, all terrain levels, rider mass from the gate, observation noise | one controlled condition |
| Averaging | episodes that ended in that iteration, transients after command changes included | steady state only, per robot |
| Can separate | nothing: one number per iteration | rider mass, CoM offset |
| Behaviour | speed / yaw error, falls | also pitch oscillation, torque level, torque chatter |

TensorBoard tells you whether training is progressing. The eval tells you how the finished policy behaves under conditions you chose.

## What the current eval can't answer

- **"Does the policy work?"** There is only one scenario (constant speed on flat ground) and no pass/fail definition.
- **Transients:** acceleration, braking and response to a step are thrown away by the 4 s warm-up, even though they are what the rider feels.
- **Turning, terrain, disturbances:** no turning, no rough ground or slopes, no moving rider.
- **PID vs RL:** the metrics live inside `twb_env.py`, so every new metric means editing the environment and re-running the simulation.

## A better evaluation, in `src/TwoWheelBalance/evaluation/` next to `tasks/`

The idea is to split it into recording (in Isaac, the same for every controller) and analysis (plain Python, rerun as often as you like):

| file | role |
|---|---|
| `scenarios.py` | fixed test cases: command profile over time + conditions |
| `recorder.py` | logs per-step signals of all robots to an `.npz` (speed, yaw rate, pitch, pitch rate, forward acceleration, torques, falls, command, rider mass) |
| `metrics.py` | computes the metrics from the `.npz`, no Isaac needed |
| `report.py` | tables and plots; compares several runs (RL vs PID, torque vs velocity drive) |

Scenarios, each run at 40 / 80 / 120 kg with fixed seeds:
1. **Standstill, 20 s:** pure balance, drift, oscillation.
2. **Step 0 → 1 → 0 m/s:** rise time, overshoot, braking.
3. **Autopilot profile (sine and ramps):** this is scenario B, and the PID follows the same profile.
4. **Turning:** steps in yaw rate, circles.
5. **Scenario 3 on rough ground and on slopes.**
6. **Scenario 3 with a moving rider:** drift and posture changes on.

Metrics per robot, summarised per scenario and mass:
- **Safety:** falls, largest pitch.
- **Tracking:** RMS speed and yaw-rate error over the whole profile, transients included; rise time and overshoot in scenario 2.
- **Comfort / oscillation** (Antonio's request): RMS pitch rate, RMS forward acceleration and jerk of the seat.
- **Effort:** RMS torque, time at the torque limit, torque reversals per second.
- **Pass/fail per robot:** no fall, speed RMS < 0.2 m/s, yaw-rate RMS < 0.3 rad/s, pitch-rate RMS below a limit to agree on. "The balance policy works" would then mean, for example, at least 95 % passing in every flat-ground scenario. That's the quantitative definition Antonio asked for.

On the implementation: the profiles don't need a new task. In evaluation mode, `TwbEnv` can overwrite the velocity command at every step with the scenario's profile, with resampling switched off. The rider model, the handlebar observation and the PID action all read that same command, so they follow the profile automatically. The Makefile would get `make eval SCENARIO=step CHECKPOINT=…`, `make eval_suite` (all scenarios) and `make report RUNS="…"`.

Should I write it? I'd start with the recorder, the profile override, scenarios 1–3 and the metrics and report scripts. That's enough for the PID vs RL comparison this week; terrain, turning and the moving rider can follow.

## Plots from make eval

After `make eval ...` the script runs by itself and writes, next to the CSV:
- `eval_<date>.png`: speed reached, speed error (with the 0.2 m/s pass line), pitch oscillation, |torque|,
  torque reversals and falls, all against rider mass; CoM offset vs speed error if the CoM was randomised
- `eval_<date>.md`: the same per 20 kg group as a table, with the pass rate (pass = no fall and error < 0.2 m/s)

Options: `TRAINED_KG=40` shades the masses the rider policy never saw; `make eval_plot` replots the newest CSV;
`make eval_plot CSV="a.csv b.csv" LABELS="RL PID"` compares runs. Needs numpy + matplotlib in the Python that
`make` calls (`PYTHON=...` to change it; `python -m pip install matplotlib` if it is missing). Runs on a laptop too:
copy the CSV and call the script directly.

command example 

```bash
make eval_plot CSV="logs/rsl_rl/twb/week_12/5_entropy_coeff=0.1_successful+run/*.csv logs/rsl_rl/twb/week_12/6_PID/*.csv" TRAINED_KG=40
```
