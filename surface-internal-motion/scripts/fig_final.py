"""Figures in the cross-validation framing, from results/all_cases.csv and results/all_locations.csv.gz.
Figure 1: breath-hold example (overlay, displacement field, surrogate) and landmark error. Figure 4: raw data by dataset,
ratio by dataset, largest surrogate window for a 5 mm margin (table and lung-shaped map).

Usage: python scripts/fig_final.py out_dir
"""
import sys, os, glob
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); P = "surface-internal-motion"; MARGIN = 5.0
DS = {"Learn2Reg": ("data/l2r_ds", "data/l2r/selectedCases_nii/lungMasks", f"{P}/results/learn2reg", "#1F4E79"),
      "DIR-Lab COPDgene": ("data/copd_ds", "data/copd_lm", f"{P}/results/dirlab_copd", "#C0561F"),
      "TCIA radiotherapy": ("data/vent_ds", "data/vent_lm", f"{P}/results/ventilation", "#2E7D5B")}
SP = [0.625, 0.645, 0.652, 0.590, 0.647, 0.633, 0.625, 0.586, 0.664, 0.742]; MUTED, RULE = "#5C5C5C", "#C9C9C9"
LOBES = ["upper", "middle", "lower"]; GNAME = {"upper": "upper lobes", "middle": "middle lobe", "lower": "lower lobes"}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
def letter(ax, s, color="#111111", xy=(0.03, 0.97)):
    ax.text(*xy, s, transform=ax.transAxes, fontsize=12, weight="bold", va="top", color=color, zorder=10, bbox=dict(facecolor="black", edgecolor="none", pad=1.5) if color == "white" else None)
A = pd.read_csv(f"{P}/results/all_cases.csv"); A["excluded"] = A.excluded.fillna(""); OK = A[(A.excluded == "") & (A.marker >= 3)]
L = pd.read_csv(f"{P}/results/all_locations.csv.gz"); L = L[L.case.isin(OK.case)].copy(); L["ratio"] = L.d3_mm / L.marker
L["w"] = 1.0 / L.groupby(["case", "group"]).ratio.transform("size")
def wq(v, w, q):
    o = np.argsort(v); c = np.cumsum(w[o]) / w.sum(); return float(np.interp(q, c, v[o]))
info = {}

# ---------------------------------------------------------------- Figure 4
fig = plt.figure(figsize=(7.5, 5.7))
ax = fig.add_axes([0.07, 0.61, 0.25, 0.32]); XM = float(np.ceil(OK.marker.max() / 5) * 5 + 2)
ax.plot([0, XM], [0, XM], color="#111111", lw=1.0, ls=(0, (4, 2)))
for ds, (_, _, _, col) in DS.items():
    q = OK[OK.dataset == ds]
    for k, mk in zip(LOBES, ("o", "s", "^")): ax.scatter(q.marker, q[f"d3_{k}"], s=13, color=col, marker=mk, alpha=0.85, linewidths=0)
ax.set_xlim(0, XM); ax.set_ylim(0, float(np.ceil(OK[[f"d3_{k}" for k in LOBES]].max().max() / 10) * 10)); ax.tick_params(labelsize=8)
ax.set_xlabel("Surrogate AP displacement (mm)", fontsize=8.5); ax.set_ylabel("Lobe 3D displacement (mm)", fontsize=8.5)
ax.legend(handles=[Line2D([], [], marker=m_, ls="", ms=4, color=MUTED, label=GNAME[k]) for k, m_ in zip(LOBES, ("o", "s", "^"))], loc="lower right", fontsize=7, frameon=False, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=c_[3], label=f"{d_} (n = {int((OK.dataset == d_).sum())})") for d_, c_ in DS.items()], loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=3, fontsize=8, frameon=False, handletextpad=0.2, columnspacing=1.2)
letter(ax, "A")
ax = fig.add_axes([0.41, 0.61, 0.21, 0.32]); rng = np.random.default_rng(1); med = {}; iqr = {}
for kk, k in enumerate(LOBES):
    for j, (ds, (_, _, _, col)) in enumerate(DS.items()):
        q = OK[OK.dataset == ds]; f = q[f"d3_{k}"] / q.marker; x0 = kk + (j - 1) * 0.26
        ax.scatter(x0 + rng.uniform(-0.06, 0.06, len(f)), f, s=8, color=col, linewidths=0, alpha=0.85, zorder=3)
        if len(f):
            ax.boxplot([f.dropna()], positions=[x0], widths=0.2, whis=(10, 90), showfliers=False, manage_ticks=False, zorder=1, boxprops=dict(color="#111111", lw=0.7), whiskerprops=dict(color="#111111", lw=0.7), capprops=dict(color="#111111", lw=0.7), medianprops=dict(color="#111111", lw=1.5))
            med[(k, ds)] = float(f.median()); iqr[(k, ds)] = (float(f.quantile(0.25)), float(f.quantile(0.75)))
    fa = OK[f"d3_{k}"] / OK.marker; med[(k, "All")] = float(fa.median()); iqr[(k, "All")] = (float(fa.quantile(0.25)), float(fa.quantile(0.75)))
ax.axhline(1, color="#111111", lw=0.8, ls=(0, (4, 2)))
ax.set_xticks(range(3)); ax.set_xticklabels(LOBES, fontsize=8.5); ax.set_ylim(0, 12); ax.tick_params(labelsize=8)
ax.set_ylabel("Lobe displacement per mm of\nsurrogate displacement (ratio)", fontsize=8.5); letter(ax, "B")
# C: largest surrogate window that keeps tumor displacement within the margin, by lobe and dataset
ax = fig.add_axes([0.755, 0.795, 0.24, 0.125]); cols = list(DS) + ["All"]
T = np.array([[MARGIN / med[(k, c)] if (k, c) in med else np.nan for c in cols] for k in LOBES])
ax.imshow(np.ma.masked_invalid(T), cmap="RdYlGn", vmin=0, vmax=6, aspect="auto", alpha=0.75)
for i in range(3):
    for j in range(len(cols)):
        if np.isfinite(T[i, j]):
            ax.text(j, i - 0.16, f"{T[i, j]:.1f}", ha="center", va="center", fontsize=8.5, weight="bold" if cols[j] == "All" else "normal")
            lo, hi = iqr[(LOBES[i], cols[j])]; ax.text(j, i + 0.27, f"{MARGIN / hi:.1f}\u2013{MARGIN / lo:.1f}", ha="center", va="center", fontsize=6)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(["L2R", "COPD", "TCIA", "All"], fontsize=7); ax.set_yticks(range(3)); ax.set_yticklabels([GNAME[k].capitalize() for k in LOBES], fontsize=7.5); ax.tick_params(length=0, pad=2)
ax.set_title(f"Largest breathing surrogate window (mm)\nthat keeps tumor displacement within {MARGIN:.0f} mm\n(median; interquartile range below)", fontsize=7, pad=3, loc="right")
for sp_ in ax.spines.values(): sp_.set_visible(False)
fig.text(0.648, 0.955, "C", fontsize=12, weight="bold", va="top")
# second table: internal margin needed for a given surrogate window (all datasets)
ax = fig.add_axes([0.755, 0.585, 0.24, 0.125]); WW = [2, 3, 4, 5]
T2 = np.array([[w_ * med[(k, "All")] for w_ in WW] for k in LOBES])
ax.imshow(T2, cmap="RdYlGn_r", vmin=0, vmax=16, aspect="auto", alpha=0.75)
for i in range(3):
    for j in range(len(WW)):
        ax.text(j, i - 0.16, f"{T2[i, j]:.0f}", ha="center", va="center", fontsize=8.5)
        lo, hi = iqr[(LOBES[i], "All")]; ax.text(j, i + 0.27, f"{WW[j] * lo:.0f}\u2013{WW[j] * hi:.0f}", ha="center", va="center", fontsize=6)
ax.set_xticks(range(len(WW))); ax.set_xticklabels([f"{w_} mm" for w_ in WW], fontsize=7); ax.set_yticks(range(3)); ax.set_yticklabels([GNAME[k].capitalize() for k in LOBES], fontsize=7.5); ax.tick_params(length=0, pad=2)
ax.set_title("Tumor displacement (mm) for a breathing\nsurrogate window of (median; interquartile range)", fontsize=7, pad=3, loc="right")
for sp_ in ax.spines.values(): sp_.set_visible(False)
info["margin_table"] = {GNAME[k]: {f"{w_} mm": round(float(T2[i, j]), 1) for j, w_ in enumerate(WW)} for i, k in enumerate(LOBES)}
info["window_table"] = {GNAME[k]: {c: round(float(T[i, j]), 1) for j, c in enumerate(cols)} for i, k in enumerate(LOBES)}; info["ratio_iqr"] = {f"{k}|{c}": [round(v[0], 2), round(v[1], 2)] for (k, c), v in iqr.items()}; info["ratio_median"] = {f"{k}|{c}": round(v, 2) for (k, c), v in med.items()}
# D: lung-shaped map of the largest window
NG = (16, 12, 16); FINE = (64, 48, 64); shape_sum = np.zeros(FINE[::-1], np.float32); dims = []; nrm = []
for ds, (sc, lmd, R, _) in DS.items():
    for c in OK[OK.dataset == ds].case:
        ih = sitk.ReadImage(f"{sc}/{c}_insp.nii.gz"); isx, isy, isz = ih.GetSpacing(); iox, ioy, ioz = ih.GetOrigin()
        M = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f"{lmd}/{c}_insp.nii.gz", sitk.sitkUInt8), ih, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
        w = np.nonzero(M); lo = [int(v.min()) for v in w]; hi = [int(v.max()) + 1 for v in w]; crop = M[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float32)
        shape_sum += ndi.zoom(crop, [a / b for a, b in zip(FINE[::-1], crop.shape)], order=1); dims.append([(hi[2] - lo[2]) * isx, (hi[1] - lo[1]) * isy, (hi[0] - lo[0]) * isz])
        rg = pd.read_csv(f"{R}/rigid_ref.csv").set_index("case").loc[c]; p = L[L.case == c]
        # inspiration position of each location (expiration position plus full displacement), normalised to the inspiration lung box
        px = p.x_mm + p.lr_mm + rg.tx; py = p.y_mm - p.ap_mm + rg.ty; pz = p.z_mm - p.cc_mm + rg.tz
        nrm.append(pd.DataFrame(dict(nx=((px - iox) / isx - lo[2]) / (hi[2] - lo[2]), ny=((py - ioy) / isy - lo[1]) / (hi[1] - lo[1]), nz=((pz - ioz) / isz - lo[0]) / (hi[0] - lo[0])), index=p.index))
N = pd.concat(nrm); L = L.join(N); shape = shape_sum / len(dims) >= 0.5; DX, DY, DZ = np.mean(dims, axis=0); ncase = OK.case.nunique()
ix = np.clip((L.nx * NG[0]).astype(int), 0, NG[0] - 1); iy = np.clip((L.ny * NG[1]).astype(int), 0, NG[1] - 1); iz = np.clip((L.nz * NG[2]).astype(int), 0, NG[2] - 1)
def proj(a, b, na, nb):
    t = L.assign(a=a, b=b).groupby(["case", "a", "b"]).ratio.median().reset_index(); g_ = t.groupby(["a", "b"]).ratio.agg(["median", "size"]).reset_index()
    g_ = g_[g_["size"] >= max(4, ncase // 8)]; M = np.full((nb, na), np.nan); M[g_.b, g_.a] = g_["median"]; return M
def fill(M):
    idx = ndi.distance_transform_edt(np.isnan(M), return_distances=False, return_indices=True); return M[tuple(idx)]
NORM = matplotlib.colors.Normalize(0, 6); Hm = 0.47
for k_, (M, sil, wd, xl) in enumerate(((proj(ix, iz, NG[0], NG[2]), shape.any(axis=1), DX, ("Right", "Left")), (proj(iy, iz, NG[1], NG[2]), shape.any(axis=2), DY, ("Anterior", "Posterior")))):
    wfig = Hm * 5.7 / 7.5 * wd / DZ; ax = fig.add_axes([0.17 + k_ * 0.37, 0.055, wfig, Hm])
    big = ndi.zoom(MARGIN / fill(M), [sil.shape[0] / M.shape[0], sil.shape[1] / M.shape[1]], order=1); big = np.where(sil, big, np.nan)
    im2 = ax.imshow(big, origin="lower", cmap="RdYlGn", norm=NORM, extent=[0, wd, 0, DZ], interpolation="bilinear")
    ax.contour(np.linspace(0, wd, sil.shape[1]), np.linspace(0, DZ, sil.shape[0]), sil.astype(float), [0.5], colors="#111111", linewidths=0.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(f"{xl[0]}                    {xl[1]}", fontsize=8, labelpad=2)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    if k_ == 0: ax.set_ylabel("Caudal                    Cranial", fontsize=8); ax.text(-0.14, 0.99, "D", transform=ax.transAxes, fontsize=12, weight="bold", va="top")
cax = fig.add_axes([0.865, 0.12, 0.014, 0.30]); cb = fig.colorbar(im2, cax=cax, extend="max"); cb.ax.tick_params(labelsize=7.5)
cax.set_title(f"Largest breathing\nsurrogate window (mm)\nthat keeps tumor\ndisplacement within {MARGIN:.0f} mm", fontsize=7.5, pad=5)
fig.savefig(out / "fig4.png", dpi=200); plt.close(fig)
info.update(cases_total=int(len(A)), cases_used=int(ncase), used_by_dataset=OK.groupby("dataset").size().to_dict(), stage=A.groupby(["dataset", "stage"]).size().to_dict().__str__(), locations=int(len(L)),
            marker_median=A[A.excluded == ""].groupby("dataset").marker.median().round(1).to_dict(),
            r_cc={k: round(float(np.corrcoef(OK.marker, OK[f"cc_{k}"])[0, 1]), 2) for k in LOBES}, r_ap={k: round(float(np.corrcoef(OK.marker, OK[f"ap_{k}"])[0, 1]), 2) for k in LOBES},
            r_marker_surface=round(float(A[A.excluded == ""][["marker", "surface"]].dropna().corr().iloc[0, 1]), 2))

# ---------------------------------------------------------------- Figure 1: example and landmark error
c = "copd_01"; sc, lmd, R, _ = DS["DIR-Lab COPDgene"]
ex = sitk.ReadImage(f"{sc}/{c}_exp.nii.gz", sitk.sitkFloat32); ih = sitk.ReadImage(f"{sc}/{c}_insp.nii.gz", sitk.sitkFloat32)
sx, sy, sz = ex.GetSpacing(); E, I = sitk.GetArrayFromImage(ex), sitk.GetArrayFromImage(ih)
Lm = sitk.GetArrayFromImage(sitk.ReadImage(f"{lmd}/{c}_exp.nii.gz")) > 0; w = np.nonzero(Lm); jc = int(w[1].mean()); ic = int(w[2][w[2] < w[2].mean()].mean())
F = np.load(f"{R}/points/{c}_dvf_ca3.npy").astype(np.float32); win = lambda a: np.clip((a + 1000) / 900, 0, 1); mag = np.linalg.norm(F, axis=-1)
def wslice(f, plane):
    if plane == "cor": zz, xx = np.mgrid[0:E.shape[0], 0:E.shape[2]].astype(np.float32); yy = np.full_like(zz, jc); dd = None if f is None else f[:, jc]
    else: zz, yy = np.mgrid[0:E.shape[0], 0:E.shape[1]].astype(np.float32); xx = np.full_like(zz, ic); dd = None if f is None else f[:, :, ic]
    d0, d1, d2 = (0, 0, 0) if dd is None else (dd[..., 0], dd[..., 1], dd[..., 2])
    return ndi.map_coordinates(I, np.stack([zz + d2 / sz, yy + d1 / sy, xx + d0 / sx]), order=1, mode="constant", cval=-1000)
ZH = E.shape[0] * sz; XW = E.shape[2] * sx; YW = E.shape[1] * sy; wds = [YW, XW, XW]; FH = 0.64 * 7.5 * ZH / sum(wds) / 0.92
fig = plt.figure(figsize=(7.5, FH)); x = 0.0; NORMD = matplotlib.colors.Normalize(0, float(np.ceil(np.quantile(mag[Lm], 0.99) / 10) * 10))
st = sitk.GetArrayFromImage(sitk.ReadImage(f"seg_copd/{c}_exp/sternum.nii.gz")) > 0; zlo = np.nonzero(st.any(axis=(1, 2)))[0][0] * sz
for k, (plane, f, wd) in enumerate((("sag", None, YW), ("cor", None, XW), ("cor", F, XW))):
    fx = E[:, :, ic] if plane == "sag" else E[:, jc, :]; mv = wslice(f, plane); rgb = np.stack([win(fx), win(mv), win(mv)], -1)
    wfig = 0.92 * FH / 7.5 * wd / ZH; ax = fig.add_axes([x, 0.04, wfig, 0.92]); ax.imshow(rgb, origin="lower", extent=[0, wd, 0, ZH], aspect="auto", interpolation="bilinear")
    if k == 0:                                               # level of the marker-block surrogate on the anterior skin
        body = E[:, :, ic] > -500; zi = int(zlo / sz); yskin = np.argmax(body[zi]) * sy; ax.plot([yskin - 8, yskin - 8], [zlo - 15, zlo + 15], color="white", lw=3)
    if k == 2:
        s2 = (max(1, int(round(18 / sz))), max(1, int(round(18 / sx)))); zz, xx = np.mgrid[s2[0] // 2:E.shape[0]:s2[0], s2[1] // 2:E.shape[2]:s2[1]]; m = ndi.binary_erosion(Lm[:, jc, :], iterations=2)[zz, xx]
        qv = ax.quiver(xx[m] * sx, zz[m] * sz, F[zz, jc, xx, 0][m], F[zz, jc, xx, 2][m], mag[zz, jc, xx][m], cmap="plasma", norm=NORMD,
                       angles="xy", scale_units="xy", scale=1, width=0.009, headwidth=3.5, edgecolor="black", linewidth=0.3)
    ax.axis("off"); letter(ax, "ABC"[k], color="white"); x += wfig + 0.006
tu, tf = [], []
for i in range(1, 11):
    cc = f"copd_{i:02d}"; fp = f"{R}/points/{cc}_dvf_ca3.npy"
    if not os.path.exists(fp): continue
    sp = (SP[i - 1], SP[i - 1], 2.5); src = f"data/dirlab_copd/copd{i}/copd{i}/copd{i}"; nz = os.path.getsize(src + "_eBHCT.img") // (512 * 512 * 2)
    lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{src}_300_{tag}_xyz_r1.txt")[:, :3])
    pi, pe = lm("iBH"), lm("eBH"); d_ = np.load(fp).astype(np.float32); idx = np.stack([pe[:, 2] / 2.0, pe[:, 1] / 1.5, pe[:, 0] / 1.5])
    d = np.stack([ndi.map_coordinates(d_[..., q], idx, order=1, mode="nearest") for q in range(3)], 1); tu.append(np.linalg.norm(pi - pe, axis=1)); tf.append(np.linalg.norm(pe + d - pi, axis=1))
tu, tf = np.concatenate(tu), np.concatenate(tf)
cax = fig.add_axes([x + 0.004, 0.2, 0.011, 0.6]); cb = fig.colorbar(qv, cax=cax); cb.ax.tick_params(labelsize=7); cax.set_title("mm", fontsize=7.5, pad=3)
ax = fig.add_axes([x + 0.135, 0.33, 0.99 - x - 0.135, 0.62])
for v, col, lab in ((tu, MUTED, "no registration"), (tf, "#1F4E79", "registered")):
    v = np.sort(v); ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=col, lw=1.5, label=lab)
ax.set_xlim(0, 45); ax.set_ylim(0, 100); ax.set_xlabel("Landmark error (mm)", fontsize=8.5); ax.set_ylabel("Landmarks (%)", fontsize=8.5); ax.tick_params(labelsize=8); ax.legend(fontsize=7.5, frameon=False, loc="lower right"); letter(ax, "D")
fig.savefig(out / "fig1.png", dpi=200); plt.close(fig)
info["landmarks"] = dict(n=int(len(tf)), disp_median=round(float(np.median(tu)), 1), err_median=round(float(np.median(tf)), 1), err_mean=round(float(tf.mean()), 1), within3=round(100 * float((tf <= 3).mean())), within5=round(100 * float((tf <= 5).mean())))
import json; json.dump(info, open(out / "numbers.json", "w"), indent=1, default=str); print(json.dumps(info, indent=1, default=str))
