"""Consistency checks on the plotted points of Figure 2 that need no replay recipe. Run: python checks.py

Reads the points CSV written by extract_figure_points.py (and replay.py's compare.csv). Needs numpy only.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "npj-Imaging-2026-PMC12852897-10.1038--s44303-025-00136-5-plotted-feature-scatter.csv"
rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
cmp_ = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
fam = defaultdict(list)
for r, c in zip(rows, cmp_):
    fam[(r["panel"], r["family"])].append((r, c))
U = np.random.RandomState(5489).random_sample(30000)
print("1. Points and families: %d points; per panel and family: %s" % (
    len(rows), {f"{p}{f}": len(v) for (p, f), v in fam.items()}))
same = all(len(fam[("a", f)]) == len(fam[("b", f)]) for f in ("F1", "F2", "F3", "F4", "F5"))
print("   panels a and b have the same number of points in every family:", same,
      "(%d points per panel)" % sum(len(v) for (p, f), v in fam.items() if p == "a"))

print("\n2. x axis (Variability): equally spaced within each family, i.e. np.linspace(lo, hi, n)")
for (p, f), v in fam.items():
    x = np.array([float(r["Variability"]) for r, c in v])
    d = np.diff(x)
    print(f"   panel {p} {f}: n={len(x):3d}, x from {x[0]:.4f} to {x[-1]:.4f}, step {d.mean():.5f}, "
          f"step range {d.min():.5f}-{d.max():.5f}")

print("\n3. Stream positions of the y values (draw numbers, 0-based) in order of position")
blocks = sorted((int(v[0][1]["stream_position"]), p, f, len(v)) for (p, f), v in fam.items())
prev_end = None
for first, p, f, n in blocks:
    gap = "" if prev_end is None else f"  gap of {first - prev_end} draws before it" if first != prev_end else "  directly after the previous block"
    print(f"   {first:6d}-{first + n - 1:6d}  panel {p} {f} (n={n}){gap}")
    prev_end = first + n
print("   panel a: one run of 505 consecutive draws, 7575-8079; draws 0-7574 and 8080-12119 are not used by "
      "the dots (not explained)")

print("\n4. Which stream offset fits? Correlation of each family's published AUC with seed-5489 draws at every offset")
for (p, f), v in fam.items():
    y = np.array([float(r["Discriminability (AUC)"]) for r, c in v])
    n = len(y)
    idx = np.arange(len(U) - n)[:, None] + np.arange(n)[None, :]
    Z = U[idx]
    cor = ((Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True) * ((y - y.mean()) / y.std())).mean(1)
    o = np.argsort(-np.abs(cor))
    print(f"   panel {p} {f}: best offset {o[0]} (r = {cor[o[0]]:+.6f}); runner-up offset {o[1]} (|r| = {abs(cor[o[1]]):.3f})")

print("\n5. Least-squares line AUC = lo + (hi - lo) * u through each family (no constants assumed)")
for (p, f), v in fam.items():
    y = np.array([float(r["Discriminability (AUC)"]) for r, c in v])
    first = int(v[0][1]["stream_position"])
    u = U[first:first + len(y)]
    b, a = np.polyfit(u, y, 1)
    print(f"   panel {p} {f}: lo = {a:.5f}, hi = {a + b:.5f}, largest residual {np.abs(y - a - b * u).max():.1e} AUC "
          f"({np.abs(y - a - b * u).max() * 164.51:.4f} pt)")

print("\n6. Triangle anchor (panel b): mean(published - generated) AUC when a triangle is placed at its centroid")
for f in ("F1", "F2", "F3", "F4", "F5"):
    v = fam[("b", f)]
    y = np.array([float(r["Discriminability (AUC)"]) for r, c in v])
    g = np.array([float(c["AUC_generated"]) for r, c in v])
    print(f"   panel b {f}: {np.mean(y - g):+.1e}  (a triangle placed at its bounding-box centre would be 0.6 pt = "
          f"{0.6 / 164.51:.4f} AUC higher)")

print("\n7. The paper's boxes (rectangles of the vector figure, in pt) and the families inside them")
print('   Introduction: "...primarily F5 in Fig. 2(a) but primarily F4 in Fig. 2(b)" for the blue boxes.')
BOXES = {  # (panel, colour): (x0, y0, x1, y1) in PDF points
    ("a", "blue"): (246.333, 97.587, 276.673, 127.927), ("a", "red"): (329.263, 152.199, 369.717, 182.54),
    ("b", "blue"): (417.25, 96.575, 439.5, 116.802), ("b", "red"): (513.327, 155.233, 542.656, 179.506)}
for (p, c), (x0, y0, x1, y1) in BOXES.items():
    cnt = defaultdict(int)
    for (pp, f), v in fam.items():
        if pp != p:
            continue
        for r, _ in v:
            if x0 <= float(r["x_pt"]) <= x1 and y0 <= float(r["y_pt"]) <= y1:
                cnt[f] += 1
    tot = sum(cnt.values())
    print(f"   panel {p} {c} box: {tot} points inside, by family {dict(sorted(cnt.items()))}")

print("\n8. Same features in both panels? The text says one discriminability (Y-axis) is plotted against two variability")
print("   measures (X-axes); the five families have the same sizes in both panels. Is the set of AUC values of a family the same?")
for f in ("F1", "F2", "F3", "F4", "F5"):
    A = np.array([float(r["Discriminability (AUC)"]) for r, c in fam[("a", f)]])
    B = np.array([float(r["Discriminability (AUC)"]) for r, c in fam[("b", f)]])
    sd = np.abs(np.sort(A) - np.sort(B)).max()
    print(f"   {f}: n={len(A)}; AUC range in (a) {A.min():.3f}-{A.max():.3f}, in (b) {B.min():.3f}-{B.max():.3f}; "
          f"largest difference between the sorted AUC lists of (a) and (b): {sd:.3f}")
