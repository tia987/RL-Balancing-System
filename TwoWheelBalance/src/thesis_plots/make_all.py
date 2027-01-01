"""Draw every figure and table of the report:   python TwoWheelBalance/src/thesis_plots/make_all.py

Also writes figures/sources.csv (figure, file, SHA-256 of everything the figures were drawn from) and
figures/log_files.txt (the CSVs among them, to add them to git although logs/ is ignored, see README.md).
"""
import csv

from setup import *

import autopilot_error
import autopilot_track
import authority
import balance
import chair
import distillation
import mass_sensor
import model
import pendulum
import results_table
import robustness
import signals
import speed_range
import terrain
from common import FIGURES, LOGS, MISSING, SOURCES, in_repo, os

if __name__ == "__main__":
    print("logs:", LOGS)
    for script in (chair, pendulum, model, signals, terrain, distillation,                   # chapters 2 and 3
                   robustness, results_table, autopilot_track, autopilot_error, authority,   # 4.2 and 4.3
                   balance, mass_sensor, speed_range):                                       # 4.1 and 4.4
        script.draw()
    with open(os.path.join(FIGURES, "sources.csv"), "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["figure", "file", "sha256"])
        writer.writerows(SOURCES)
    logs = sorted({file for _, file, _ in SOURCES if file.startswith(in_repo(LOGS) + "/") and file.endswith(".csv")})
    with open(os.path.join(FIGURES, "log_files.txt"), "w") as f:
        f.writelines(file + "\n" for file in logs)
    print("wrote figures/sources.csv, figures/log_files.txt")
    if MISSING:
        print(f"\nnot found, left out of the figures (looked in {in_repo(LOGS)}):\n  " + "\n  ".join(sorted(MISSING)))
