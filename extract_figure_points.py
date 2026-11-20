"""Read the plotted points of Figure 2a and 2b out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1038--s44303-025-00136-5.pdf (open access, not redistributed with this repository).
Writes `<name>.csv` (one row per plotted point) and `axes.csv` (the tick marks used for the axes).

How it works. Figure 2 is on page 3 of the PDF (vector graphics). Panel (a) draws circles, panel (b)
triangles, in five colours (the feature families F1-F5 of the legend). Each point is drawn as a few
overlapping paths (a translucent fill, an opaque ring or a stroked outline); the script takes the
complete outline of each point (ring or stroke) and ignores the fragments of translucent fills.
  - circle: centre = centre of the outline's bounding box.
  - triangle (apex up): centre = centroid = bounding-box centre + height / 6 towards the base.
Axes: the tick marks (short lines next to a numeric label) give value = a + b * coordinate by least squares.
Within a family the points are numbered 1..n by increasing x (their drawing order is the same).
The coordinates of a point are stored to about 0.001 pt in the PDF.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
DOI = "10.1038--s44303-025-00136-5"
PDF = HERE / "sources" / f"{DOI}.pdf"
OUT = HERE / "npj-Imaging-2026-PMC12852897-10.1038--s44303-025-00136-5-plotted-feature-scatter.csv"
AXES = HERE / "axes.csv"
PAGE = 3

# panel -> (plot-area x range in pt, label of the x axis)
PANELS = {"a": (237.0, 376.0, "Variability (IS)"), "b": (409.0, 548.0, "Variability (CV)")}
Y_RANGE = (72.0, 188.0)
# legend colours of the families (rounded RGB of the opaque outline)
FAMILIES = {(0.31, 0.31, 0.31): "F1", (0.79, 0.09, 0.11): "F2", (0.13, 0.45, 0.71): "F3",
            (0.41, 0.31, 0.64): "F4", (0.13, 0.54, 0.27): "F5"}


def rgb(c):
    return None if c is None else tuple(round(float(v), 2) for v in c)


def complete_outline(d):
    """True for the opaque ring (filled, 3.13 or 4.19 pt wide) or the stroked outline of a point."""
    ops = [it[0] for it in d["items"]]
    w = d["rect"][2] - d["rect"][0]
    if d["type"] == "s":
        return (len(ops) == 4 and abs(w - 2.84) < 0.02) or (len(ops) == 3 and abs(w - 3.69) < 0.02)
    return d["type"] == "f" and ((len(ops) == 11 and abs(w - 3.13) < 0.02) or (len(ops) == 13 and abs(w - 4.19) < 0.02))


def read_points(page):
    pts = []
    order = 0
    for d in page.get_cdrawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        order += 1
        if not complete_outline(d):
            continue
        x0, y0, x1, y1 = d["rect"]
        col = rgb(d["color"] if d["type"] == "s" else d["fill"])
        if col not in FAMILIES or not Y_RANGE[0] < y0 < Y_RANGE[1]:
            continue
        panel = next((p for p, (a, b, _) in PANELS.items() if a < x0 < b), None)
        if panel is None:
            continue
        triangle = len([it for it in d["items"]]) in (3, 13)
        h = y1 - y0
        pts.append({"panel": panel, "family": FAMILIES[col], "order": order, "x": (x0 + x1) / 2,
                    "y": (y0 + y1) / 2 + (h / 6 if triangle else 0.0), "marker": "triangle" if triangle else "circle"})
    return pts


# The tick labels of the figure are drawn as outlines, not as text, so they cannot be read from the PDF.
# They were read off the rendered figure: x ticks 0, 0.2, ..., 1 (left to right), y ticks 0.4, 0.6, 0.8, 1 (bottom to top).
X_LABELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
Y_LABELS = [0.4, 0.6, 0.8, 1.0]


def ticks(page):
    """Tick marks: (panel, axis, coordinate pt, label)."""
    xt, yt = defaultdict(list), defaultdict(list)
    for d in page.get_cdrawings(extended=True):
        if d.get("type") != "s" or len(d["items"]) != 1 or d["items"][0][0] != "l":
            continue
        x0, y0, x1, y1 = d["rect"]
        if x1 - x0 < 0.01 and 2.5 < y1 - y0 < 3.5 and y0 > 180:            # x tick, bottom edge of the plot area
            xt["a" if x0 < 400 else "b"].append(x0)
        elif y1 - y0 < 0.01 and 2.5 < x1 - x0 < 3.5 and (x0 < 245 or 405 < x0 < 413):   # y tick, left edge
            yt["a" if x0 < 400 else "b"].append(y0)
    out = []
    for panel in PANELS:
        xs, ys = sorted(xt[panel]), sorted(yt[panel], reverse=True)
        assert len(xs) == len(X_LABELS) and len(ys) == len(Y_LABELS), (panel, xs, ys)
        out += [(panel, "x", p, v) for p, v in zip(xs, X_LABELS)]
        out += [(panel, "y", p, v) for p, v in zip(ys, Y_LABELS)]
    return out


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    pts = read_points(page)
    tk = ticks(page)
    cal, axes_rows = {}, []
    for panel in PANELS:
        for axis in "xy":
            t = sorted((p, v) for pa, ax, p, v in tk if pa == panel and ax == axis)
            c, v = np.array([a for a, _ in t]), np.array([b for _, b in t])
            slope, icpt = np.polyfit(c, v, 1)
            cal[(panel, axis)] = (icpt, slope)
            print(f"panel {panel} {axis} axis: {len(t)} ticks, value = {icpt:.5f} + {slope:.6f} * pt, "
                  f"largest tick residual {np.abs(icpt + slope * c - v).max():.5f}")
            axes_rows += [{"panel": panel, "axis": axis, "tick_pt": f"{a:.3f}", "tick_label": f"{b:g}"} for a, b in t]
    rows = []
    by = defaultdict(list)
    for p in pts:
        by[(p["panel"], p["family"])].append(p)
    for panel in PANELS:
        for fam in FAMILIES.values():
            v = sorted(by[(panel, fam)], key=lambda p: p["x"])
            for k, p in enumerate(v, 1):
                ax_, bx_ = cal[(panel, "x")]
                ay_, by_ = cal[(panel, "y")]
                rows.append({"panel": panel, "family": fam, "point": k, "draw_order": p["order"],
                             "marker": p["marker"], "x_pt": f"{p['x']:.4f}", "y_pt": f"{p['y']:.4f}",
                             "Variability": f"{ax_ + bx_ * p['x']:.6f}",
                             "Discriminability (AUC)": f"{ay_ + by_ * p['y']:.6f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes_rows[0]))
        w.writeheader()
        w.writerows(axes_rows)
    n = defaultdict(int)
    for r in rows:
        n[(r["panel"], r["family"])] += 1
    print(f"wrote {OUT.name}: {len(rows)} points; per panel and family: {dict(n)}")


if __name__ == "__main__":
    main()
