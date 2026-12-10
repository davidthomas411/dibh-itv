"""One-figure statement of the study question, drawn on real CT slices of one pair.

Usage: python scripts/infographic.py scans_dir results_dir out.png [case]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=2.5, foreground="black")]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, body_mask

scans, R, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
P1, P2, MUTED = "#8FBCE6", "#E9A271", "#5C5C5C"
sp = pd.read_csv(R / "surrogate_by_pair.csv"); wt = pd.read_csv(R / "surrogate_window_table.csv")
qc = pd.read_csv(R / "registration_qc.csv").set_index("case")
if len(sys.argv) > 4:
    case = sys.argv[4]
else:
    c = sp[(sp.group == "lower lobes") & sp.marker.between(8, 14)].copy()
    c["ratio"] = c.d3 / c.marker
    c = c[c.case.map(qc.vessel_dist_after_mm) < 1.5]
    case = c.iloc[(c.ratio - c.ratio.median()).abs().argsort().iloc[0]].case


def load(ph):
    img = sitk.ReadImage(str(scans / f"{case}_{ph}.nii.gz"), sitk.sitkFloat32)
    return img, sitk.GetArrayFromImage(img)


exh, ex = load("exp"); inh, ih = load("insp")
sx, sy, sz = exh.GetSpacing(); ox, oy, oz = exh.GetOrigin(); iox, ioy, ioz = inh.GetOrigin(); isx, isy, isz = inh.GetSpacing()
pts = pd.read_csv(R / "points" / f"{case}_points_abs.csv")
low = pts[pts.lobe == "lower_lobe_right"]
m = low[["si_mm", "ap_mm", "lr_mm"]].mean()
# a lower-lobe grid point whose displacement is close to the lobe mean and mostly in the sagittal plane
score = ((low.si_mm - m.si_mm) ** 2 + (low.ap_mm - m.ap_mm) ** 2 + 4 * low.lr_mm ** 2 + 0.02 * (low.depth_mm - 25) ** 2)
pt = low.loc[score.idxmin()]
ix = int(round((pt.x_mm - ox) / sx)); iix = int(round((pt.x_mm - iox) / isx))
# inhale slice resampled onto the exhale z range (same scanner frame)
kz = np.clip(np.round((oz + np.arange(ex.shape[0]) * sz - ioz) / isz).astype(int), 0, ih.shape[0] - 1)
ky = np.clip(np.round((oy + np.arange(ex.shape[1]) * sy - ioy) / isy).astype(int), 0, ih.shape[1] - 1)
sag_e = ex[:, :, ix]; sag_i = ih[np.ix_(kz, ky, [iix])][:, :, 0]


def skin_y(sag, zrow):
    body = sag > -400
    col = body[zrow]
    run = np.convolve(col.astype(int), np.ones(8, int), "valid") == 8
    return int(np.argmax(run))


z_m = int(round(20 / sz))                                # tracked point: 20 mm above the lowest imaged slice
ye, yi = skin_y(sag_e, z_m), skin_y(sag_i, z_m)
d_marker = (ye - yi) * sy
pz, py = (pt.z_mm - oz) / sz, (pt.y_mm - oy) / sy
qz, qy = pz - pt.si_mm / sz, py - pt.ap_mm / sy          # inhale position: caudal is -z, anterior is -y
d_lung = float(np.hypot(pt.si_mm, pt.ap_mm))

fig = plt.figure(figsize=(8.5, 7.2), dpi=200); fig.patch.set_facecolor("white")
fig.text(0.04, 0.955, "Study question", fontsize=13, weight="bold")
fig.text(0.04, 0.92, "Respiratory tracking follows one point on the chest (marker block or SGRT point).\n"
                      "When that point stays inside a 3 mm or 5 mm window, how far can the lung target move?", fontsize=10.5, va="top", linespacing=1.4)
H = ex.shape[0]
ext = [0, ex.shape[1] * sy, 0, H * sz]                   # mm: x axis posterior ->, y axis cranial up
for n, (img, title) in enumerate(((sag_e, "End expiration"), (sag_i, "Full inspiration"))):
    ax = fig.add_axes([0.04, 0.475 - 0.385 * n, 0.62, 0.345])
    ax.imshow(img[::-1], cmap="gray", vmin=-1000, vmax=300, extent=ext, aspect="equal")
    ax.set_title(title, fontsize=10.5, loc="left", pad=3); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    X = lambda yv: yv * sy
    Z = lambda zv: (zv + 0.5) * sz
    ax.plot(X(ye), Z(z_m), "o", ms=7, mfc="none" if n else P1, mec=P1, mew=1.6)
    ax.plot(X(py), Z(pz), "o", ms=7, mfc="none" if n else P1, mec=P1, mew=1.6)
    if n:
        ax.plot(X(yi), Z(z_m), "o", ms=7, color=P2)
        ax.plot(X(qy), Z(qz), "o", ms=7, color=P2)
        ax.annotate("", xy=(X(yi), Z(z_m)), xytext=(X(ye), Z(z_m)), arrowprops=dict(arrowstyle="-|>", color=P2, lw=1.6))
        ax.annotate("", xy=(X(qy), Z(qz)), xytext=(X(py), Z(pz)), arrowprops=dict(arrowstyle="-|>", color=P2, lw=1.6))
        ax.text(X(yi) + 4, Z(z_m) + 12, f"{d_marker:.0f} mm", color="white", fontsize=10, weight="bold", path_effects=HALO)
        ax.text(max(X(py), X(qy)) + 9, (Z(pz) + Z(qz)) / 2, f"{d_lung:.0f} mm", color="white", fontsize=10, weight="bold", va="center", path_effects=HALO)
    else:
        ax.text(X(ye) + 9, Z(z_m) + 3, "tracked point on the chest", color="white", fontsize=9.5, va="center", path_effects=HALO)
        ax.text(X(py) + 9, Z(pz), "lung tissue, right lower lobe", color="white", fontsize=9.5, va="center", path_effects=HALO)
    ax.text(0.01, 0.5, "anterior", transform=ax.transAxes, color="white", fontsize=8, rotation=90, va="center", path_effects=HALO); ax.text(0.99, 0.5, "posterior", transform=ax.transAxes, color="white", fontsize=8, ha="right", rotation=90, va="center", path_effects=HALO)
    ax.text(0.5, 0.985, "cranial", transform=ax.transAxes, color="white", fontsize=8, ha="center", va="top", path_effects=HALO)
mk = wt[(wt.surrogate == "marker") & (wt.group == "lower lobes")].iloc[0]
x0 = 0.69
fig.text(x0, 0.80, "This patient", fontsize=10.5, weight="bold", va="top")
fig.text(x0, 0.765, f"Tracked point: {d_marker:.0f} mm AP\nLung tissue: {d_lung:.0f} mm\n({pt.si_mm:.0f} mm CC, {pt.ap_mm:.0f} mm AP)\nRatio: {d_lung / d_marker:.1f}",
         fontsize=10, va="top", linespacing=1.5)
fig.text(x0, 0.56, f"All patients, lower lobes", fontsize=10.5, weight="bold", va="top")
fig.text(x0, 0.525, f"Ratio: median {mk.factor_median:.1f},\nrange {mk.factor_min:.1f} to {mk.factor_max:.1f}\n\n"
                    f"3 mm window on the point:\nlung moves {mk.int_3mm_median:.0f} mm (median),\n{mk.int_3mm_p90:.0f} mm (90th percentile)\n\n"
                    f"5 mm window on the point:\nlung moves {mk.int_5mm_median:.0f} mm (median),\n{mk.int_5mm_p90:.0f} mm (90th percentile)",
         fontsize=10, va="top", linespacing=1.45)
fig.text(0.04, 0.065, f"Sagittal CT of one patient ({case.replace('_', ' ')}) at the two breath-hold states, same scanner coordinates. "
                      "Open circles: positions at end expiration.\nFilled circles: positions at full inspiration, from the skin surface and from deformable registration.",
         fontsize=8.5, color=MUTED, va="top", linespacing=1.4)
fig.savefig(out, dpi=200)
print(case, "marker %.1f lung %.1f (CC %.1f AP %.1f LR %.1f)" % (d_marker, d_lung, pt.si_mm, pt.ap_mm, pt.lr_mm))
