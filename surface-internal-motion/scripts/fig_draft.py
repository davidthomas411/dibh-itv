"""Draft figures on all processed cohorts: Figure 2 (breath-hold overlay example with landmark error) and Figure 4
(raw data, ratio per patient, lookup table, lung-shaped map of the ratio).

Usage: python scripts/fig_draft.py out_dir [field_suffix]
"""
import sys, os, json, glob
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); SUF = sys.argv[2] if len(sys.argv) > 2 else "dvf"
P = "surface-internal-motion"
C = {"copd": ("data/copd_ds", "data/copd_lm", f"{P}/results/dirlab_copd"), "vent": ("data/vent_ds", "data/vent_lm", f"{P}/results/ventilation"),
     "l2r": ("data/l2r_ds", "data/l2r/selectedCases_nii/lungMasks", f"{P}/results/learn2reg")}
SP = [0.625, 0.645, 0.652, 0.590, 0.647, 0.633, 0.625, 0.586, 0.664, 0.742]
BLUE, ORANGE, GREEN, MUTED, RULE = "#1F4E79", "#C0561F", "#2E7D5B", "#5C5C5C", "#C9C9C9"
GROUPS = ["upper lobes", "middle lobe", "lower lobes"]; GCOL = dict(zip(GROUPS, (BLUE, GREEN, ORANGE)))
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
def letter(ax, s, color="#111111"):
    ax.text(0.03, 0.97, s, transform=ax.transAxes, fontsize=12, weight="bold", va="top", color=color, zorder=10, bbox=dict(facecolor="black", edgecolor="none", pad=1.5) if color == "white" else None)

# ------------------------------------------------------------------ data
NG = (16, 12, 16); FINE = (64, 48, 64)                           # (x, y, z) grids in the lung-normalised box
pts, sur, shape_sum, dims, maps = [], [], np.zeros(FINE[::-1], np.float32), [], {}
for co, (sc, lmd, R) in C.items():
    if not os.path.exists(f"{R}/surrogate_by_pair.csv"): continue
    s_ = pd.read_csv(f"{R}/surrogate_by_pair.csv"); s_["cohort"] = co; sur.append(s_)
    for f in sorted(glob.glob(f"{R}/points/*_points_abs.csv")):
        c = Path(f).name.replace("_points_abs.csv", ""); p = pd.read_csv(f); p["case"] = c; p["cohort"] = co
        ih = sitk.ReadImage(f"{sc}/{c}_insp.nii.gz"); isx, isy, isz = ih.GetSpacing(); iox, ioy, ioz = ih.GetOrigin()
        L = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f"{lmd}/{c}_insp.nii.gz", sitk.sitkUInt8), ih, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
        w = np.nonzero(L); lo = [int(v.min()) for v in w]; hi = [int(v.max()) + 1 for v in w]
        crop = L[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
        shape_sum += ndi.zoom(crop, [a / b for a, b in zip(FINE[::-1], crop.shape)], order=1); dims.append([(hi[2] - lo[2]) * isx, (hi[1] - lo[1]) * isy, (hi[0] - lo[0]) * isz])
        # inspiration position of every point, normalised to the inspiration lung box
        p["nx"] = ((p.x_mm + p.lr_mm - iox) / isx - lo[2]) / (hi[2] - lo[2]); p["ny"] = ((p.y_mm - p.ap_mm - ioy) / isy - lo[1]) / (hi[1] - lo[1]); p["nz"] = ((p.z_mm - p.si_mm - ioz) / isz - lo[0]) / (hi[0] - lo[0])
        pts.append(p)
SUR = pd.concat(sur, ignore_index=True); one = SUR.drop_duplicates("case")
PP = pd.concat(pts, ignore_index=True).merge(one[["case", "marker"]], on="case"); PP = PP[PP.marker >= 3].copy(); PP["ratio"] = PP.d3_mm / PP.marker
PP["group"] = np.where(PP.lobe.str.contains("upper"), GROUPS[0], np.where(PP.lobe.str.contains("middle"), GROUPS[1], GROUPS[2]))
PP["w"] = 1.0 / PP.groupby(["case", "group"]).ratio.transform("size")
ncase = one.case.nunique(); nrat = PP.case.nunique(); shape = shape_sum / len(dims) >= 0.5; DX, DY, DZ = np.mean(dims, axis=0)
def wq(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o]) / w.sum(); return float(np.interp(q, c, v[o]))

# ------------------------------------------------------------------ Figure 4
fig = plt.figure(figsize=(7.5, 5.6))
ax = fig.add_axes([0.07, 0.60, 0.25, 0.34]); XM = float(np.ceil(one.marker.max() / 5) * 5 + 2)
ax.plot([0, XM], [0, XM], color="#111111", lw=1.0, ls=(0, (4, 2)))
for g, mk in zip(GROUPS, ("o", "s", "^")):
    q = SUR[SUR.group == g].dropna(subset=["marker"]); ax.scatter(q.marker, q.d3, s=13, color=GCOL[g], marker=mk, alpha=0.85, linewidths=0, label=g.capitalize())
ax.set_xlim(0, XM); ax.set_ylim(0, float(np.ceil(SUR.d3.max() / 10) * 10)); ax.tick_params(labelsize=8)
ax.set_xlabel("Surrogate AP displacement (mm)", fontsize=8.5); ax.set_ylabel("Lobe 3D displacement (mm)", fontsize=8.5)
ax.legend(loc="upper right", fontsize=7, frameon=False, handletextpad=0.1, borderaxespad=0.0, labelspacing=0.2); letter(ax, "A")
ax = fig.add_axes([0.41, 0.60, 0.20, 0.34]); rng = np.random.default_rng(1)
for kk, g in enumerate(GROUPS):
    q = SUR[SUR.group == g]
    for off, s_, mk in ((-0.17, "marker", "o"), (0.17, "surface", "s")):
        u = q[q[s_] >= 3]; f = u.d3 / u[s_]
        ax.scatter(kk + off + rng.uniform(-0.05, 0.05, len(f)), f, s=8, color=GCOL[g], marker=mk, facecolors=GCOL[g] if mk == "o" else "none", linewidths=0.7)
        ax.plot([kk + off - 0.13, kk + off + 0.13], [f.median()] * 2, color="#111111", lw=1.3)
ax.set_xticks(range(3)); ax.set_xticklabels(["upper", "middle", "lower"], fontsize=8.5); ax.set_ylim(0, 12.5); ax.tick_params(labelsize=8)
ax.set_ylabel("Lobe displacement per mm of\nsurrogate displacement (ratio)", fontsize=8.5)
ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, color="#111111", label="marker block"), Line2D([], [], marker="s", ls="", ms=4, mfc="none", color="#111111", label="surface region")],
          loc="upper right", fontsize=7, frameon=False, handletextpad=0.1, borderaxespad=0.0, labelspacing=0.2); letter(ax, "B")
# C: lookup table
ax = fig.add_axes([0.755, 0.60, 0.235, 0.34]); W = [1, 2, 3, 4, 5]; rows_, labs = [], []
for g in GROUPS:
    q = PP[PP.group == g]
    for pc, nm in ((0.5, "half"), (0.9, "90%")):
        r_ = wq(q.ratio.values, q.w.values, pc); rows_.append([w_ * r_ for w_ in W]); labs.append(f"{g.split()[0].capitalize()}, {nm}")
T = np.array(rows_); im = ax.imshow(T, cmap="YlOrRd", vmin=0, vmax=30, aspect="auto")
for i in range(T.shape[0]):
    for j in range(T.shape[1]): ax.text(j, i, f"{T[i, j]:.0f}", ha="center", va="center", fontsize=8.5, color="white" if T[i, j] > 20 else "#111111")
ax.set_xticks(range(5)); ax.set_xticklabels(W, fontsize=8); ax.set_yticks(range(6)); ax.set_yticklabels(labs, fontsize=7.5); ax.tick_params(length=0)
ax.set_xlabel("Surrogate deviation (mm)", fontsize=8.5); ax.set_title("Lung displacement not exceeded (mm)", fontsize=8, pad=4, loc="right")
for sp_ in ax.spines.values(): sp_.set_visible(False)
ax.text(-0.66, 1.0, "C", transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")
# D: lung-shaped map
ix = np.clip((PP.nx * NG[0]).astype(int), 0, NG[0] - 1); iy = np.clip((PP.ny * NG[1]).astype(int), 0, NG[1] - 1); iz = np.clip((PP.nz * NG[2]).astype(int), 0, NG[2] - 1)
def proj(a, b, na, nb):
    t = PP.assign(a=a, b=b).groupby(["case", "a", "b"]).ratio.median().reset_index(); g_ = t.groupby(["a", "b"]).ratio.agg(["median", "size"]).reset_index()
    g_ = g_[g_["size"] >= max(4, nrat // 8)]; M = np.full((nb, na), np.nan); M[g_.b, g_.a] = g_["median"]; return M
def fill(M):                                                   # nearest filled cell, so the smooth picture has no holes inside the lung
    idx = ndi.distance_transform_edt(np.isnan(M), return_distances=False, return_indices=True); return M[tuple(idx)]
NORM = matplotlib.colors.Normalize(0, 5); Hm = 0.47
for k_, (M, sil, wd, xl) in enumerate(((proj(ix, iz, NG[0], NG[2]), shape.any(axis=1), DX, ("Right", "Left")), (proj(iy, iz, NG[1], NG[2]), shape.any(axis=2), DY, ("Anterior", "Posterior")))):
    wfig = Hm * 5.6 / 7.5 * wd / DZ; x0 = 0.20 + k_ * 0.36
    ax = fig.add_axes([x0, 0.055, wfig, Hm])
    big = ndi.zoom(fill(M), [sil.shape[0] / M.shape[0], sil.shape[1] / M.shape[1]], order=1); big = np.where(sil, big, np.nan)
    im2 = ax.imshow(big, origin="lower", cmap="plasma", norm=NORM, extent=[0, wd, 0, DZ], interpolation="bilinear")
    ax.contour(np.linspace(0, wd, sil.shape[1]), np.linspace(0, DZ, sil.shape[0]), sil.astype(float), [0.5], colors="#111111", linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(f"{xl[0]}                    {xl[1]}", fontsize=8, labelpad=2)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    if k_ == 0: ax.set_ylabel("Caudal                    Cranial", fontsize=8); ax.text(-0.14, 0.99, "D", transform=ax.transAxes, fontsize=12, weight="bold", va="top")
cax = fig.add_axes([0.86, 0.12, 0.014, 0.32]); cb = fig.colorbar(im2, cax=cax, extend="max"); cb.ax.tick_params(labelsize=7.5)
cax.set_title("Lung displacement per mm\nof surrogate displacement", fontsize=7.5, pad=5)
fig.savefig(out / "fig4_draft.png", dpi=200); plt.close(fig)
allq = {k: wq(PP.ratio.values, PP.w.values, k) for k in (.5, .9)}
print(f"cases {ncase} (ratios from {nrat} with surrogate >= 3 mm), locations {len(PP)}; ratio 50% {allq[.5]:.1f}, 90% {allq[.9]:.1f}; at or below 1: {100 * float((PP.w * (PP.ratio <= 1)).sum() / PP.w.sum()):.0f}%")
print("lookup rows", labs); print(np.round(T, 0))
print("by cohort median lobe ratio:", SUR[SUR.marker >= 3].assign(r=lambda d: d.d3 / d.marker).groupby(["cohort", "group"]).r.median().round(1).to_dict())

# ------------------------------------------------------------------ Figure 2: breath-hold overlay example with landmark error
c = "copd_01"; sc, lmd, R = C["copd"]; fin = "dvf_ca3" if os.path.exists(f"{R}/points/{c}_dvf_ca3.npy") else "dvf"
ex = sitk.ReadImage(f"{sc}/{c}_exp.nii.gz", sitk.sitkFloat32); ih = sitk.ReadImage(f"{sc}/{c}_insp.nii.gz", sitk.sitkFloat32)
sx, sy, sz = ex.GetSpacing(); E, I = sitk.GetArrayFromImage(ex), sitk.GetArrayFromImage(ih)
L = sitk.GetArrayFromImage(sitk.ReadImage(f"{lmd}/{c}_exp.nii.gz")) > 0; w = np.nonzero(L); jc = int(w[1].mean()); ic = int(w[2][w[2] < w[2].mean()].mean())
F = np.load(f"{R}/points/{c}_{fin}.npy").astype(np.float32); win = lambda a: np.clip((a + 1000) / 900, 0, 1)
def wslice(f, plane):
    if plane == "cor": zz, xx = np.mgrid[0:E.shape[0], 0:E.shape[2]].astype(np.float32); yy = np.full_like(zz, jc); dd = None if f is None else f[:, jc]
    else: zz, yy = np.mgrid[0:E.shape[0], 0:E.shape[1]].astype(np.float32); xx = np.full_like(zz, ic); dd = None if f is None else f[:, :, ic]
    d0, d1, d2 = (0, 0, 0) if dd is None else (dd[..., 0], dd[..., 1], dd[..., 2])
    return ndi.map_coordinates(I, np.stack([zz + d2 / sz, yy + d1 / sy, xx + d0 / sx]), order=1, mode="constant", cval=-1000)
ZH = E.shape[0] * sz; wds = [E.shape[2] * sx, E.shape[2] * sx, E.shape[1] * sy, E.shape[1] * sy]
FH = 0.70 * 7.5 * ZH / sum(wds) / 0.92                         # figure height so the four panels take 70% of the width
fig = plt.figure(figsize=(7.5, FH)); k = 0; x = 0.0
for plane, wd in (("cor", wds[0]), ("sag", wds[2])):
    for f in (None, F):
        fx = E[:, jc, :] if plane == "cor" else E[:, :, ic]; rgb = np.stack([win(fx), win(wslice(f, plane)), win(wslice(f, plane))], -1)[::-1]
        wfig = 0.92 * FH / 7.5 * wd / ZH; ax = fig.add_axes([x, 0.04, wfig, 0.92]); ax.imshow(rgb, aspect="auto", interpolation="bilinear"); ax.axis("off"); letter(ax, "ABCD"[k], color="white"); k += 1; x += wfig + 0.006
tre_u, tre_f, ncp = [], [], 0
for i in range(1, 11):
    cc = f"copd_{i:02d}"; fp = f"{R}/points/{cc}_dvf_ca3.npy"
    if not os.path.exists(fp): continue
    ncp += 1; sp = (SP[i - 1], SP[i - 1], 2.5); src = f"data/dirlab_copd/copd{i}/copd{i}/copd{i}"; nz = os.path.getsize(src + "_eBHCT.img") // (512 * 512 * 2)
    lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{src}_300_{tag}_xyz_r1.txt")[:, :3])
    pi, pe = lm("iBH"), lm("eBH"); d_ = np.load(fp).astype(np.float32); idx = np.stack([pe[:, 2] / 2.0, pe[:, 1] / 1.5, pe[:, 0] / 1.5])
    d = np.stack([ndi.map_coordinates(d_[..., q], idx, order=1, mode="nearest") for q in range(3)], 1)
    tre_u.append(np.linalg.norm(pi - pe, axis=1)); tre_f.append(np.linalg.norm(pe + d - pi, axis=1))
tre_u, tre_f = np.concatenate(tre_u), np.concatenate(tre_f)
ax = fig.add_axes([x + 0.075, 0.33, 0.99 - x - 0.075, 0.62])
for v, col, lab in ((tre_u, MUTED, "no registration"), (tre_f, BLUE, "registered")):
    v = np.sort(v); ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=col, lw=1.5, label=lab)
ax.set_xlim(0, 45); ax.set_ylim(0, 100); ax.set_xlabel("Landmark error (mm)", fontsize=8.5); ax.set_ylabel("Landmarks (%)", fontsize=8.5); ax.tick_params(labelsize=8)
ax.legend(fontsize=7.5, frameon=False, loc="lower right"); letter(ax, "E")
fig.savefig(out / "fig2_draft.png", dpi=200); plt.close(fig)
print(f"fig2: {ncp} COPD cases, {len(tre_f)} landmarks; displacement {tre_u.mean():.1f} (SD {tre_u.std():.1f}); error {tre_f.mean():.1f} (SD {tre_f.std():.1f}), median {np.median(tre_f):.1f}, 95th {np.quantile(tre_f, .95):.1f}")
