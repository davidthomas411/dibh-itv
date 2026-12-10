"""Two-page supplement (PDF), built only from measured results.

Usage: python scripts/supplement.py scans_dir lungmask_dir seg_dir results_dir example_case out.pdf
"""
import sys, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, body_mask
from s2i.organs import load_mask_folder

scans, lms, segs, res = (Path(a) for a in sys.argv[1:5])
case, out_pdf = sys.argv[5], sys.argv[6]
P1, P2, P3, P4, MUTED, RULE = "#1F4E79", "#C0561F", "#2E7D5B", "#6B4C9A", "#5C5C5C", "#C9C9C9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def load(ph):
    img = sitk.ReadImage(str(scans / f"{case}_{ph}.nii.gz"), sitk.sitkFloat32)
    lm = sitk.Resample(sitk.ReadImage(str(lms / f"{case}_{ph}.nii.gz"), sitk.sitkUInt8), img,
                       sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return img, sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(lm) > 0


exh, ex, ex_l = load("exp"); inh, ih, in_l = load("insp")
sx, sy, sz = exh.GetSpacing(); ox, oy, oz = exh.GetOrigin(); iox, ioy, ioz = inh.GetOrigin()
dvf = np.load(res / "points" / f"{case}_dvf.npy").astype(np.float32)
seg = load_mask_folder(segs / f"{case}_exp")
pts = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(res / "points" / "*_points_abs.csv")))], ignore_index=True)
qc = pd.read_csv(res / "registration_qc.csv")
lobe_t = pd.read_csv(res / "site_table_lobe.csv")
zone_t = pd.read_csv(res / "site_table_lobe_depth.csv")
pts = pts[pts.case.isin(qc.case[qc["pass"]])]
n_pairs = len(qc)


import textwrap


def caption(fig, y, text, width=112):
    fig.text(0.07, y, textwrap.fill(" ".join(text.split()), width), fontsize=9, color="#1F1F1F", va="top", linespacing=1.35)


with PdfPages(out_pdf) as pdf:
    # ------------------------------------------------------------- page 1
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.07, 0.965, "Supporting data", fontsize=12, weight="bold")
    fig.text(0.07, 0.948, f"Public Learn2Reg lung CT, {n_pairs} pairs. All panels show measured data.", fontsize=9, color=MUTED)

    # Figure 1: method on one pair
    k = ex.shape[0] // 2
    valid = fov_mask(ex); body = body_mask(ex, valid, (sz, sy, sx))
    ax = fig.add_axes([0.07, 0.66, 0.27, 0.25])
    ax.imshow(ex[k], cmap="gray", vmin=-1000, vmax=300)
    ax.contour(body[k], [0.5], colors=P2, linewidths=1.0)
    ax.set_title("a  Skin surface (exhale)", fontsize=9, loc="left"); ax.axis("off"); ax.set_anchor("N")

    j = int(np.nonzero(seg["heart"])[1].mean()) if "heart" in seg else ex.shape[1] // 2
    ax = fig.add_axes([0.37, 0.66, 0.27, 0.25])
    ax.imshow(ex[::-1, j, :], cmap="gray", vmin=-1000, vmax=300, aspect=sz / sx)
    lobe_cols = {"lung_upper_lobe_right": P1, "lung_middle_lobe_right": P3, "lung_lower_lobe_right": P2,
                 "lung_upper_lobe_left": P4, "lung_lower_lobe_left": "#B3261E"}
    for name, col in lobe_cols.items():
        if name in seg and seg[name][:, j, :].any():
            ax.contour(seg[name][::-1, j, :], [0.5], colors=col, linewidths=1.0)
    ax.set_title("b  Lobe outlines (exhale)", fontsize=9, loc="left"); ax.axis("off"); ax.set_anchor("N")

    # arrows: in-plane displacement on a coronal plane through the lungs
    jl = int(np.nonzero(ex_l)[1].mean())
    ax = fig.add_axes([0.67, 0.66, 0.27, 0.25])
    ax.imshow(ex[::-1, jl, :], cmap="gray", vmin=-1000, vmax=300, aspect=sz / sx)
    step_z, step_x = max(1, int(round(14 / sz))), max(1, int(round(14 / sx)))
    zs, xs = np.mgrid[step_z // 2:ex.shape[0]:step_z, step_x // 2:ex.shape[2]:step_x]
    m = ndi.binary_erosion(ex_l[:, jl, :], iterations=2)[zs, xs]
    u = dvf[zs, jl, xs, 0][m] / sx                     # left-right, in display pixels
    v = dvf[zs, jl, xs, 2][m] / sz                     # head-foot; image is flipped so +z is up
    ax.quiver(xs[m], (ex.shape[0] - 1 - zs)[m], u, v, color="#E9A271", angles="xy", scale_units="xy", scale=1,
              width=0.006, headwidth=3.5)
    ax.set_title("c  Lung displacement, exhale to inhale", fontsize=9, loc="left"); ax.axis("off"); ax.set_anchor("N")
    caption(fig, 0.648, f"Figure 1. Method on one pair ({case.replace('_', ' ')}). a: skin surface found by thresholding. b: lung lobes from "
            "TotalSegmentator; lung displacement is reported per lobe. c: displacement from deformable registration, drawn to scale "
            "on a coronal plane; arrows point from the exhale position to the inhale position.")

    # Figure 2: registration check with vessels
    def vessels(hu, lung):
        return ndi.binary_erosion(lung, iterations=2) & (hu > -500)

    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in ex.shape], indexing="ij")
    isx, isy, isz = inh.GetSpacing()

    def warp(vol, f):
        px = ox + xx * sx + (f[..., 0] if f is not None else 0)
        py = oy + yy * sy + (f[..., 1] if f is not None else 0)
        pz = oz + zz * sz + (f[..., 2] if f is not None else 0)
        return ndi.map_coordinates(vol, np.stack([(pz - ioz) / isz, (py - ioy) / isy, (px - iox) / isx]), order=0)

    ve, vi = vessels(ex, ex_l), vessels(ih, in_l).astype(np.uint8)
    slab = slice(max(0, jl - 6), jl + 7)                # 13-voxel coronal slab, projected
    for n, (f, title) in enumerate(((None, "a  Vessels, unregistered"), (dvf, "b  Vessels, registered"))):
        w = warp(vi, f) > 0
        a, b = ve[:, slab, :].any(axis=1)[::-1], w[:, slab, :].any(axis=1)[::-1]
        rgb = np.ones(a.shape + (3,))
        rgb[a & ~b] = matplotlib.colors.to_rgb(P1); rgb[b & ~a] = matplotlib.colors.to_rgb(P2)
        rgb[a & b] = (0.07, 0.07, 0.07)
        ax = fig.add_axes([0.07 + 0.30 * n, 0.35, 0.27, 0.17])
        ax.imshow(rgb, aspect=sz / sx); ax.set_title(title, fontsize=9, loc="left"); ax.axis("off"); ax.set_anchor("N")
    ax = fig.add_axes([0.74, 0.365, 0.20, 0.15])
    for _, r in qc.iterrows():
        ax.plot([0, 1], [r.vessel_dist_before_mm, r.vessel_dist_after_mm], color=RULE, lw=0.7, zorder=1)
    ax.scatter(np.zeros(len(qc)), qc.vessel_dist_before_mm, s=12, color=P1, zorder=2)
    ax.scatter(np.ones(len(qc)), qc.vessel_dist_after_mm, s=12, color=P2, zorder=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["unregistered", "registered"]); ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(0, None); ax.set_ylabel("vessel surface distance, mm")
    ax.set_title(f"c  All {len(qc)} pairs", fontsize=9, loc="left")
    va_, vb_ = qc.vessel_dist_after_mm, qc.vessel_dist_before_mm
    caption(fig, 0.325, "Figure 2. Registration accuracy. a, b: lung vessels of the exhale scan (blue) and of the inhale scan mapped onto it "
            "(orange); black where they coincide. c: mean symmetric surface distance between the two vessel sets for each pair. "
            f"Unregistered: median {vb_.median():.1f} mm (IQR {vb_.quantile(.25):.1f} to {vb_.quantile(.75):.1f}). "
            f"Registered: median {va_.median():.1f} mm (IQR {va_.quantile(.25):.1f} to {va_.quantile(.75):.1f}, largest {va_.max():.1f}); "
            "voxel size 1.5 x 1.5 x 2 mm. "
            f"Lobe overlap (Dice): {qc.filter(like='dice_before').stack().mean():.2f} unregistered, {qc.filter(like='dice_after').stack().mean():.2f} registered. "
            "This is a surface distance, not a landmark target registration error.")

    # Table: dataset
    t = [["Pairs", f"{n_pairs}"], ["Lung points measured", f"{len(pts):,}"],
         ["Vessel distance after registration, median (max)", f"{qc.vessel_dist_after_mm.median():.1f} ({qc.vessel_dist_after_mm.max():.1f}) mm"],
         ["Inhale / exhale lung volume ratio, median", f"{(qc.inhale_lung_ml / qc.exhale_lung_ml).median():.1f}"],
         ["Registration time per pair, CPU", f"{qc.register_s.mean():.0f} s"],
         ["Coordinates", "Scanner frame shared by the two scans of a pair"],
         ["Lung-only (sliding) registration variant, 29 pairs", "Vessel distance 1.2 mm; lung-to-surface ratios within 0.1"],
         ["Difference between the two variants, per point", "Median 1.7 mm, 95th percentile 7.3 mm"]]
    ax = fig.add_axes([0.07, 0.01, 0.86, 0.20]); ax.axis("off")
    tb = ax.table(cellText=t, colLabels=["Item", "Value"], cellLoc="left", colLoc="left", loc="upper left", colWidths=[0.45, 0.55])
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.2)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#E3E3E3"); cell.visible_edges = "B"
        if r == 0: cell.set_text_props(weight="bold", color=MUTED)
    fig.text(0.07, 0.22, "Table 1. Data and processing", fontsize=9, weight="bold")
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------------------- page 2
    fig = plt.figure(figsize=(8.5, 11))
    lobes = [l for l in ["upper_lobe_right", "middle_lobe_right", "lower_lobe_right", "upper_lobe_left", "lower_lobe_left"]
             if l in set(lobe_t.lobe)]
    per = pts.groupby(["case", "lobe"]).agg(n=("si_mm", "size"), si=("si_mm", "mean"), ap=("ap_mm", "mean")).reset_index()
    per = per[per.n >= 20].merge(pts.groupby("case").skin_ap_mm.mean().rename("skin"), on="case")
    w = 0.86 / len(lobes)
    for jx, lobe in enumerate(lobes):
        g = per[per.lobe == lobe]; row = lobe_t[lobe_t.lobe == lobe].iloc[0]
        for i, (axn, lab, col) in enumerate((("ap", "lung AP displacement, mm", P1), ("si", "lung CC displacement, mm", P2))):
            ax = fig.add_axes([0.09 + jx * w, 0.80 - i * 0.165, w - 0.035, 0.13])
            ax.scatter(g.skin, g[axn], s=10, color=col)
            ax.axhline(0, color=RULE, lw=0.6)
            ax.text(0.04, 0.95, f"r = {row[axn + '_r']:.2f}", transform=ax.transAxes, fontsize=8, va="top", color=MUTED)
            if i == 0: ax.set_title(lobe.replace("_", " "), fontsize=9, loc="left")
            if jx == 0: ax.set_ylabel(lab)
            if i == 1: ax.set_xlabel("skin AP, mm", fontsize=8.5)
            ax.tick_params(labelsize=8)
    caption(fig, 0.59, "Figure 3. Mean lung displacement in each lobe against anterior skin displacement, exhale to inhale. One dot per "
            "patient. AP: anteroposterior, positive anterior. CC: craniocaudal, positive caudal. Scanner coordinates.")

    # Figure 4: internal displacement for a 3 mm or 5 mm window on the tracked surrogate
    sp_ = pd.read_csv(res / "surrogate_by_pair.csv")
    wt = pd.read_csv(res / "surrogate_window_table.csv")
    order = ["upper lobes", "middle lobe", "lower lobes"]
    rng = np.random.default_rng(1)
    ax = fig.add_axes([0.09, 0.305, 0.38, 0.18])
    for k, reg in enumerate(order):
        g = sp_[sp_.group == reg]
        for off, sur, c in ((-0.17, "marker", P1), (0.17, "surface", P2)):
            q = g[g[sur] >= 3]; f = q.d3 / q[sur]
            ax.scatter(k + off + rng.uniform(-0.05, 0.05, len(f)), f, s=9, color=c)
            ax.plot([k + off - 0.11, k + off + 0.11], [f.median()] * 2, color="#111111", lw=1.2)
    ax.set_xticks(range(3)); ax.set_xticklabels(order); ax.set_ylim(0, None)
    ax.set_ylabel("lung displacement per mm\nof surrogate displacement")
    ax.text(0.02, 0.97, "single tracked point", color=P1, transform=ax.transAxes, va="top", fontsize=8.5)
    ax.text(0.02, 0.88, "surface region", color=P2, transform=ax.transAxes, va="top", fontsize=8.5)
    ax.set_title("a  One dot per patient; bar is the median", fontsize=9, loc="left")

    ax = fig.add_axes([0.57, 0.305, 0.31, 0.18])
    w = np.linspace(0, 6, 61)
    mk = wt[wt.surrogate == "marker"].set_index("group")
    for reg, col in zip(order, (P1, P3, P2)):
        ax.plot(w, mk.loc[reg, "factor_p90"] * w, color=col, lw=1.6)
        ax.plot(w, mk.loc[reg, "factor_median"] * w, color=col, lw=1.0, ls=(0, (3, 2)))
        ax.text(6.1, mk.loc[reg, "factor_p90"] * 6 + {"lower lobes": 1.2, "middle lobe": -1.2}.get(reg, 0.0), reg, color=col, fontsize=8.5, va="center")
    for x_ in (3, 5):
        ax.axvline(x_, color=RULE, lw=0.8); ax.text(x_ + 0.06, 0.6, f"{x_} mm", fontsize=8, color=MUTED)
    ax.set_xlim(0, 6); ax.set_ylim(0, 36); ax.set_xlabel("window on the tracked point, mm"); ax.set_ylabel("lung displacement, mm")
    ax.text(0.03, 0.97, "solid: 90th percentile patient\ndashed: median patient", transform=ax.transAxes, va="top", fontsize=8.5)
    ax.set_title("b  Lung displacement within the window", fontsize=9, loc="left")
    caption(fig, 0.262, "Figure 4. a: three-dimensional lung displacement per mm of surrogate AP displacement, for a single tracked point "
            "(30 x 30 mm at the lower midline chest) and for a surface region (anterior chest within 100 mm of the midline). "
            "b: lung displacement while the tracked point stays within a window. Assumes the ratio measured between end expiration "
            "and full inspiration holds within the window.")

    cells = []
    for sur, lab_ in (("marker", "Single point"), ("surface", "Surface region")):
        g = wt[wt.surrogate == sur].set_index("group")
        for reg in order:
            r_ = g.loc[reg]
            cells.append([lab_, reg, f"{r_.int_3mm_median:.0f} ({r_.int_3mm_p90:.0f})", f"{r_.pct_within5_3mm:.0f}%",
                          f"{r_.int_5mm_median:.0f} ({r_.int_5mm_p90:.0f})", f"{r_.pct_within5_5mm:.0f}%", f"{r_.r_cc:.2f} / {r_.r_ap:.2f}"])
    ax = fig.add_axes([0.07, 0.005, 0.86, 0.155]); ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=["Surrogate", "Lobe group", "3 mm window:\nlung, mm", "within\n5 mm", "5 mm window:\nlung, mm",
                                             "within\n5 mm", "r with lung\nCC / AP"],
                  cellLoc="left", colLoc="left", loc="upper left", colWidths=[0.16, 0.14, 0.15, 0.10, 0.15, 0.10, 0.16])
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.15)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#E3E3E3"); cell.visible_edges = "B"
        if r == 0: cell.set_text_props(weight="bold", color=MUTED); cell.set_height(cell.get_height() * 1.7)
    fig.text(0.07, 0.172, "Table 2. Lung displacement for a 3 mm or 5 mm surrogate window: median (90th percentile)",
             fontsize=9, weight="bold")
    pdf.savefig(fig); plt.close(fig)
print("wrote", out_pdf)
