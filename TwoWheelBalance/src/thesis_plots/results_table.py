"""Section 4.1: falls and mean speed error of every controller in every scenario, as a LaTeX table (booktabs).

Data: eval_<scenario>_*.csv of every controller.
"""
from common import CONTROLLERS, available, note, np, save_text

SCENARIOS = (("flat", "Flat ground"), ("turn", "Turning"), ("rough", "Rough ground"), ("slope", "Slopes"), ("shared_auto", "Autopilot"))


def draw():
    data = {s: available(CONTROLLERS, s) for s, _ in SCENARIOS}
    cols = [c for c in CONTROLLERS if any(c in d for d in data.values())]
    if not cols:
        return
    note("Robots that fell [%] / mean speed error [m/s] / pitch oscillation (std) [deg]")
    lines = ["% written by thesis_plots/results_table.py, do not edit by hand",
             r"\begin{tabular}{@{}l*{%d}{rr}@{}}" % len(cols), r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c[0].upper() + c[1:]}}}" for c in cols) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(len(cols))),
             "Scenario & " + " & ".join(["fell & error"] * len(cols)) + r" \\", r"\midrule"]
    for s, name in SCENARIOS:
        cells = []
        for c in cols:
            d = data[s].get(c)
            if d is None:
                cells.append("-- & --")
                continue
            fell = 100 * np.mean(d["falls"] > 0)
            cells.append(rf"{fell:.0f}\,\% & {np.mean(d['abs_err']):.2f}")
            note(f"- {s}, {c}: {fell:.1f} / {np.mean(d['abs_err']):.3f} / {np.mean(d['pitch_sd_deg']):.1f}  (n={len(d['vx'])})")
        lines += ([r"\midrule"] if s == "shared_auto" else []) + [f"{name} & " + " & ".join(cells) + r" \\"]
    save_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""]), "results/results_table.tex")


if __name__ == "__main__":
    draw()
