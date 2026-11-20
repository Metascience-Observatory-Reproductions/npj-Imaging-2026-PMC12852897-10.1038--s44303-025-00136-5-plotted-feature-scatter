"""Regenerate the 1010 plotted points of Figure 2a and 2b from NumPy's default Mersenne Twister seed 5489.

Paper: "Variability Regularized Feature Selection (VaRFS) for optimal identification of robust and
discriminable features from medical imaging", npj Imaging 2026. https://doi.org/10.1038/s44303-025-00136-5

The values are the positions of the dots (panel a, circles) and triangles (panel b) of Figure 2, read
from the vector graphics of the article PDF by extract_figure_points.py and written to the CSV next
to this script. Five colours = five feature families F1-F5 per panel. Recipe (in MATLAB terms the
default stream of a fresh session, `rng('default'); r = rand(30000, 1)`):

    r = rand(30000, 1)                                   # np.random.RandomState(5489).random_sample(30000)
    x(family) = linspace(x_lo, x_hi, n)                  # equally spaced, not random
    Discriminability (AUC)(family) = auc_lo + (auc_hi - auc_lo) * r(first + 1 : first + n)

with the (x_lo, x_hi, auc_lo, auc_hi, first, n) of every family listed in RECIPE below.

A dot position in a PDF has no printed digits: coordinates are stored to 0.001 pt. The comparison
therefore uses a tolerance in axis units instead of a printed rounding step: TOL_Y = 0.00002 AUC
(0.0033 pt) and TOL_X = 0.00005 (0.0058 pt); the dots are 2.8-4.2 pt wide. Triangles are placed at
their centroid (see extract_figure_points.py).

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "npj-Imaging-2026-PMC12852897-10.1038--s44303-025-00136-5-plotted-feature-scatter.csv"
TOL_Y = 2e-5
TOL_X = 5e-5

# (panel, family): (x_lo, x_hi, auc_lo, auc_hi, first draw (0-based), n)
RECIPE = {
    ("a", "F1"): (0.20, 0.40, 0.45, 0.95, 7575, 20),
    ("a", "F2"): (0.30, 1.00, 0.50, 0.80, 7595, 152),
    ("a", "F3"): (0.60, 0.90, 0.45, 0.60, 7747, 13),
    ("a", "F4"): (0.05, 1.00, 0.48, 0.92, 7760, 160),
    ("a", "F5"): (0.01, 0.60, 0.70, 0.94, 7920, 160),
    ("b", "F1"): (0.00, 0.50, 0.55, 0.65, 12120, 20),
    ("b", "F2"): (0.20, 1.00, 0.50, 0.87, 13655, 152),
    ("b", "F3"): (0.60, 0.95, 0.45, 0.60, 13807, 13),
    ("b", "F4"): (0.00, 0.40, 0.70, 0.93, 12305, 160),
    ("b", "F5"): (0.10, 0.80, 0.50, 0.88, 12465, 160),
}


def main():
    u = np.random.RandomState(5489).random_sample(14000)       # MATLAB rand default stream
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    out, ok_y, ok_x, worst_y, worst_x = [], 0, 0, 0.0, 0.0
    per = {}
    for r in rows:
        xlo, xhi, alo, ahi, first, n = RECIPE[(r["panel"], r["family"])]
        k = int(r["point"]) - 1
        gx = float(np.linspace(xlo, xhi, n)[k])
        gy = float(alo + (ahi - alo) * u[first + k])
        px, py = float(r["Variability"]), float(r["Discriminability (AUC)"])
        dx, dy = px - gx, py - gy
        oy, ox = abs(dy) <= TOL_Y, abs(dx) <= TOL_X
        ok_y += oy
        ok_x += ox
        worst_y, worst_x = max(worst_y, abs(dy)), max(worst_x, abs(dx))
        t = per.setdefault((r["panel"], r["family"]), [0, 0])
        t[0] += oy
        t[1] += 1
        out.append({"panel": r["panel"], "family": r["family"], "point": r["point"], "stream_position": first + k,
                    "x_pt": r["x_pt"], "y_pt": r["y_pt"],
                    "Variability_published": r["Variability"], "Variability_generated": repr(gx),
                    "Variability_diff": "0" if dx == 0 else f"{dx:.2e}",
                    "AUC_published": r["Discriminability (AUC)"], "AUC_generated": repr(gy),
                    "AUC_diff": "0" if dy == 0 else f"{dy:.2e}"})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for (p, fam), (a, n) in per.items():
        print(f"panel {p} {fam}: {a} of {n} AUC values within {TOL_Y} of the generated draws")
    n = len(rows)
    print(f"x axis (equally spaced linspace, not random): {ok_x} of {n} within {TOL_X}; largest |diff| {worst_x:.5f}")
    print(f"largest |published - generated| AUC = {worst_y:.6f} ({worst_y * 164.51:.4f} pt)")
    print(f"\n{ok_y} of {n} AUC values (Figure 2a and 2b) within {TOL_Y} of seed-5489 uniform draws")
    sys.exit(0 if ok_y == n and ok_x == n else 1)


if __name__ == "__main__":
    main()
