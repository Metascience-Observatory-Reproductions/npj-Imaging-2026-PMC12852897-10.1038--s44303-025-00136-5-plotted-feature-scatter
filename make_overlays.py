"""Overlay the generated values on Figure 2 (page 3) of the article PDF.

Left: the figure as published. Right: the same crop with
  - a red ring around every published point that replay.py reproduces,
  - a black + at the generated value (lo + (hi - lo) * u of NumPy seed 5489), at the point's own x position and
    the y position of the generated AUC (converted with the axis calibration of the extraction),
  - a grey ring around every extracted point that is not reproduced (none),
  - below each panel, the stream positions and constants of every family.
Writes overlays/figure_2_overlay.png and overlays/figure_2_zoom_panel_b_F1.png.
Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s44303-025-00136-5.pdf"
DOTS = HERE / "npj-Imaging-2026-PMC12852897-10.1038--s44303-025-00136-5-plotted-feature-scatter.csv"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
PAGE = 3
TOL_Y = 2e-5  # the tolerance of replay.py

LABELS = {  # (panel, family) -> label (stream positions, constants)
    ("a", "F1"): "draws 7575-7594: 0.45 + 0.5 u", ("a", "F2"): "draws 7595-7746: 0.50 + 0.3 u",
    ("a", "F3"): "draws 7747-7759: 0.45 + 0.15 u", ("a", "F4"): "draws 7760-7919: 0.48 + 0.44 u",
    ("a", "F5"): "draws 7920-8079: 0.70 + 0.24 u",
    ("b", "F1"): "draws 12120-12139: 0.55 + 0.1 u", ("b", "F2"): "draws 13655-13806: 0.50 + 0.37 u",
    ("b", "F3"): "draws 13807-13819: 0.45 + 0.15 u", ("b", "F4"): "draws 12305-12464: 0.70 + 0.23 u",
    ("b", "F5"): "draws 12465-12624: 0.50 + 0.38 u"}
COLOURS = {"F1": "#505050", "F2": "#c9171c", "F3": "#2173b5", "F4": "#6a4fa3", "F5": "#1f8a45"}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    cmp_ = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    pts = list(csv.DictReader(open(DOTS, encoding="utf-8")))
    d = []
    for r, c in zip(pts, cmp_):
        d.append({"panel": r["panel"], "family": r["family"], "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                  "auc": float(r["Discriminability (AUC)"]), "gen": float(c["AUC_generated"]),
                  "diff": float(c["AUC_diff"])})
    for p in "ab":  # y_pt = a * AUC + b within a panel (the axes are linear)
        rows = [r for r in d if r["panel"] == p]
        a, b = np.polyfit([r["auc"] for r in rows], [r["y"] for r in rows], 1)
        for r in rows:
            r["y_gen"] = a * r["gen"] + b
    for r in d:
        r["ok"] = abs(r["diff"]) <= TOL_Y

    page = fitz.open(PDF)[PAGE - 1]
    clip = fitz.Rect(206, 56, 562, 222)
    img = render(page, clip)
    below = 36.0  # extra white space (pt) under the crop for the key
    ext = [clip.x0, clip.x1, clip.y1 + below, clip.y0]
    ok = [r for r in d if r["ok"]]
    bad = [r for r in d if not r["ok"]]
    xy = lambda rows, k="y": ([r["x"] for r in rows], [r[k] for r in rows])
    w_in = 7.6
    h_in = w_in * (clip.height + below) / clip.width + 0.9
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=200)
    pad = np.full((int(below * ZOOM), img.shape[1], 3), 255, np.uint8)
    full = np.vstack([img, pad])
    for ax in axes:
        ax.imshow(full, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1 + below, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 2 as published", fontsize=11)
    axes[1].set_title(f"Figure 2: {len(ok)} of {len(d)} points reproduced by seed-5489 uniform draws "
                      "(MATLAB rand / NumPy)", fontsize=10)
    ax = axes[1]
    if bad:
        ax.scatter(*xy(bad), s=30, facecolors="none", edgecolors="0.55", linewidths=0.6)
    ax.scatter(*xy(ok), s=26, facecolors="none", edgecolors="#d62728", linewidths=0.35)
    ax.scatter(*xy(ok, "y_gen"), s=7, marker="+", color="black", linewidths=0.35)
    # key under each panel
    for p, x0 in (("a", 232.0), ("b", 405.0)):
        ax.text(x0, clip.y1 + 2, f"panel ({p}): y = AUC, one stream, x = np.linspace", fontsize=6.3, va="top", color="0.2")
        for i, f in enumerate(("F1", "F2", "F3", "F4", "F5")):
            ax.text(x0, clip.y1 + 6.5 + 5.0 * i, f"{f}  {LABELS[(p, f)]}", fontsize=6.3, va="top", color=COLOURS[f])
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published point, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published point, not reproduced")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.005))
    mx = max(abs(r["gen"] - r["auc"]) for r in ok)
    fig.text(0.5, 0.062, f"largest |published - generated| in the figure: {mx:.1e} AUC ({mx * 164.51:.4f} pt)",
             ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.12, wspace=0.03)
    fig.savefig(OUT / "figure_2_overlay.png")
    plt.close(fig)

    # close-up: the 20 triangles of family F1 in panel (b), to show that every + sits in the middle of its ring
    col = [r for r in d if r["panel"] == "b" and r["family"] == "F1"]
    cx, cy = xy(col)
    zc = fitz.Rect(min(cx) - 8, min(cy) - 8, max(cx) + 8, max(cy) + 8)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(7, 7 * zc.height / zc.width + 0.6), dpi=200)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(cx, cy, s=150, facecolors="none", edgecolors="#d62728", linewidths=0.8)
    axz.scatter(*xy(col, "y_gen"), s=60, marker="+", color="black", linewidths=0.8)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 2b, family F1 (close-up): red ring = published point,\nblack + = 0.55 + 0.1 u, "
                  "draws 12120-12139 of seed 5489", fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_2_zoom_panel_b_F1.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
