# Figures of the semester thesis

One script per figure. The scripts read the evaluations directly from the training logs, `logs/rsl_rl/twb`, so every
figure can be traced to the run it comes from and redrawn.

```bash
python TwoWheelBalance/src/thesis_plots/make_all.py        # all figures, into thesis_plots/figures/
python TwoWheelBalance/src/thesis_plots/robustness.py      # one figure
THESIS_LOGS=/other/place/twb python TwoWheelBalance/src/thesis_plots/make_all.py      # logs somewhere else
```

Needs only `numpy` and `matplotlib` (3.7 or newer), no Isaac Sim; `terrain.py` also needs something that reads videos
(`moviepy` from the installation script is enough). Nothing is edited by hand.

| Section | Script | What it shows | Drawn from |
|---|---|---|---|
| 2.1 | `chair.py` | chair and rider, side view to scale | URDF and meshes in `TwoWheelBalance/assets/data` |
| 2.2 | `pendulum.py` | planar model | nothing (drawing) |
| 2.2 | `model.py` | what the rider's mass changes | the LQR's model, `mdp/lqr_design.py`, and the URDF |
| 2.3 | `signals.py` | what the policy receives | nothing (drawing) |
| 3.1 | `terrain.py` | flat, rough, slopes | the student's videos |
| 3.3 | `distillation.py` | teacher and student | nothing (drawing) |
| 4.1 | `robustness.py` | who falls, with which rider | `eval_rough`, `eval_slope` |
| 4.1 | `results_table.py` | table: falls and speed error | `eval_flat`, `turn`, `rough`, `slope`, `shared_auto` |
| 4.2 | `autopilot_track.py` | speed and pitch over time | `trace_shared_auto` |
| 4.2 | `autopilot_error.py` | speed error against rider mass | `eval_shared_auto` |
| 4.2 | `authority.py` | lean counted or ignored | `trace_shared`, `trace_shared_auto` |
| 4.3 | `mass_sensor.py` | teacher against student | `eval_flat`, `eval_shared_auto` |
| 4.3 | `speed_range.py` | trained up to 2.5 or 4 m/s | `eval_sweep` |

## Which run is which

`RUNS` at the top of `common.py`. The newest CSV of a scenario in the run folder is used. What a figure was drawn from:

- `figures/numbers/<script>.md`: the numbers behind the figure (quote them in the text from there), the files and their
  SHA-256 checksums
- `figures/sources.csv`: the same list for all figures

## Handing in the data

`logs/` is ignored by git, so the repository alone does not contain the CSVs. This adds only the ones the figures use
(a few MB), at their place in `logs/`, without the checkpoints:

```bash
git add -f --pathspec-from-file=TwoWheelBalance/src/thesis_plots/figures/log_files.txt
```

## Adding a figure

1. Copy the script that is closest and give it the figure's name.
2. Say in its first lines which section it belongs to and what it is drawn from.
3. Add it to `make_all.py` and to the table above.

`figures/setup` and `figures/results` have the same layout as `images/` in the LaTeX project: copy them over.
Include the PDFs without scaling, they already have the width of the text (5.0 in).
