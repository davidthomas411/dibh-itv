"""Midline skin AP displacement against craniocaudal level (relative to the lower end of the sternum), and an example
image showing where the surrogates are placed. Usage: python scripts/surrogate_level.py out_dir"""
import sys, os, json
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, fov_edge, body_mask
from s2i.measures import _first_true
out = Path(sys.argv[1]); P = "surface-internal-motion"
DS = {"TCIA radiotherapy": ("data/vent_ds", "seg_vent", f"{P}/results/ventilation", "#2E7D5B"), "DIR-Lab COPDgene": ("data/copd_ds", "seg_copd", f"{P}/results/dirlab_copd", "#C0561F"), "Learn2Reg": ("data/l2r_ds", "seg", f"{P}/results/learn2reg", "#1F4E79")}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
A = pd.read_csv(f"{P}/results/all_cases.csv"); A["excluded"] = A.excluded.fillna(""); A = A[A.excluded == ""].set_index("case")
def skin(path):
    img = sitk.ReadImage(str(path), sitk.sitkFloat32); hu = sitk.GetArrayFromImage(img); sx, sy, sz = img.GetSpacing(); ox, oy, oz = img.GetOrigin()
    valid = fov_mask(hu); edge = fov_edge(valid); body = body_mask(hu, valid, (sz, sy, sx)); ant = _first_true(body, 1); has = ~np.isnan(ant)
    a, b = np.nonzero(has); cut = np.zeros_like(has); cut[a, b] = edge[a, ant[a, b].astype(int), b]; y = oy + ant * sy; y[cut] = np.nan
    return y, oz + np.arange(hu.shape[0]) * sz, ox + np.arange(hu.shape[2]) * sx, hu, (sx, sy, sz), (ox, oy, oz)
LEV = np.arange(-150, 201, 10.0); prof = []; rows = []
for ds, (sc, sg, R, col) in DS.items():
    rig = pd.read_csv(f"{R}/rigid_ref.csv").set_index("case")
    for c in A[A.dataset == ds].index:
        if c not in rig.index: continue
        ye, ze, xe, _, _, _ = skin(f"{sc}/{c}_exp.nii.gz"); yi, zi, xi, _, _, _ = skin(f"{sc}/{c}_insp.nii.gz")
        st = sitk.GetArrayFromImage(sitk.ReadImage(f"{sg}/{c}_exp/sternum.nii.gz")) > 0; zs = np.nonzero(st.any(axis=(1, 2)))[0]
        if len(zs) == 0: continue
        xmid = xe[0] + np.nonzero(st)[2].mean() * (xe[1] - xe[0]); zlo = ze[zs[0]]
        kz = np.clip(np.round((ze - zi[0]) / (zi[1] - zi[0])).astype(int), 0, len(zi) - 1); kx = np.clip(np.round((xe - xi[0]) / (xi[1] - xi[0])).astype(int), 0, len(xi) - 1)
        d = -(yi[np.ix_(kz, kx)] - ye) + rig.loc[c, "ty"]; mid = np.abs(xe - xmid) <= 15
        with np.errstate(all="ignore"): p = np.array([np.nanmean(d[np.ix_((ze - zlo >= l - 5) & (ze - zlo < l + 5), mid)]) if ((ze - zlo >= l - 5) & (ze - zlo < l + 5)).any() else np.nan for l in LEV])
        prof.append(pd.Series(p, index=LEV, name=c))
        abd = np.nanmean(p[(LEV >= -90) & (LEV <= -40)]) if np.isfinite(p[(LEV >= -90) & (LEV <= -40)]).sum() >= 4 else np.nan
        rows.append(dict(case=c, dataset=ds, sternum=A.loc[c, "marker"], abdomen=abd, lowest_level=LEV[np.isfinite(p)].min(), d3_lower=A.loc[c, "d3_lower"], cc_lower=A.loc[c, "cc_lower"]))
T = pd.DataFrame(rows); PR = pd.DataFrame(prof); T.to_csv(out / "surrogate_level.csv", index=False); PR.to_csv(out / "skin_profile_by_level.csv")
print(T.groupby("dataset").agg(n=("case", "size"), with_abdomen=("abdomen", "count"), lowest=("lowest_level", "median")).to_string())
u = T.dropna(subset=["abdomen"]); print(u.round(1).to_string(index=False))
v = u[(u.sternum >= 3) & (u.abdomen >= 3)]
print("n", len(v), "| lower-lobe ratio, sternum patch median", round(float((v.d3_lower / v.sternum).median()), 2), "| abdominal patch median", round(float((v.d3_lower / v.abdomen).median()), 2),
      "| r(sternum, cc_lower)", round(float(np.corrcoef(u.sternum, u.cc_lower)[0, 1]), 2), "| r(abdomen, cc_lower)", round(float(np.corrcoef(u.abdomen, u.cc_lower)[0, 1]), 2), "| abdomen/sternum displacement median", round(float((v.abdomen / v.sternum).median()), 2))
# figure: example placement and displacement against level
c = "vent_04"; sc, sg, R, col = DS["TCIA radiotherapy"]
ye, ze, xe, hue, (sx, sy, sz), (ox, oy, oz) = skin(f"{sc}/{c}_exp.nii.gz"); yi, zi, xi, hui, _, (iox, ioy, ioz) = skin(f"{sc}/{c}_insp.nii.gz")
st = sitk.GetArrayFromImage(sitk.ReadImage(f"{sg}/{c}_exp/sternum.nii.gz")) > 0; zs = np.nonzero(st.any(axis=(1, 2)))[0]; ixm = int(round(np.nonzero(st)[2].mean())); zlo, zhi = ze[zs[0]], ze[zs[-1]]
fig = plt.figure(figsize=(7.5, 3.4)); ax = fig.add_axes([0.01, 0.03, 0.40, 0.94])
ext = [oy, oy + hui.shape[1] * sy, ioz, ioz + hui.shape[0] * sz]
ax.imshow(hui[:, :, ixm], cmap="gray", vmin=-1000, vmax=300, origin="lower", extent=ext, aspect="equal")
ax.set_anchor("W")
ax.plot(ye[:, ixm], ze, color="#4FA3FF", lw=1.6); ax.plot(yi[:, ixm], zi, color="#FF9A3C", lw=1.6)
ys = np.nanmin(yi[:, ixm]); 
def bar(z0, z1, off, colr, lab):
    yy = np.nanmin(yi[(zi >= z0) & (zi <= z1), ixm]) - off; ax.plot([yy, yy], [z0, z1], color=colr, lw=3.5, solid_capstyle="butt"); ax.text(yy - 6, (z0 + z1) / 2, lab, color=colr, fontsize=8, ha="right", va="center")
bar(zlo - 15, zlo + 15, 10, "white", "marker-block patch\n(lower sternum)"); bar(zlo, zhi, 22, "#7FC8A4", "surface region\n(length of sternum)"); bar(zlo - 90, zlo - 40, 10, "#FFD54A", "abdominal patch\n(40-90 mm below)")
ax.set_facecolor("black"); ax.set_xlim(ext[0] - 150, ext[1] - 60); ax.set_xticks([]); ax.set_yticks([]); [sp_.set_visible(False) for sp_ in ax.spines.values()]; ax.text(0.03, 0.97, "A", transform=ax.transAxes, fontsize=12, weight="bold", va="top", color="white", bbox=dict(facecolor="black", edgecolor="none", pad=1.5))
ax = fig.add_axes([0.52, 0.15, 0.46, 0.78])
for ds, (_, _, _, colr) in DS.items():
    q = PR.loc[[c_ for c_ in PR.index if A.loc[c_, "dataset"] == ds]]
    if len(q) == 0: continue
    n_ok = q.notna().sum(); m = q.median().where(n_ok >= max(3, len(q) // 3))
    ax.plot(m.values, LEV, color=colr, lw=1.8, label=f"{ds} (n = {len(q)})")
    ax.fill_betweenx(LEV, q.quantile(.25).where(n_ok >= max(3, len(q) // 3)), q.quantile(.75).where(n_ok >= max(3, len(q) // 3)), color=colr, alpha=0.13, linewidth=0)
ax.axhline(0, color="#111111", lw=0.8, ls=(0, (4, 2))); ax.text(ax.get_xlim()[1], 3, "lower end of sternum", fontsize=7.5, ha="right", va="bottom")
ax.axhspan(-90, -40, color="#FFD54A", alpha=0.18, linewidth=0); ax.set_ylim(-150, 200)
ax.set_xlabel("Midline skin AP displacement (mm)", fontsize=8.5); ax.set_ylabel("Level above lower end of sternum (mm)", fontsize=8.5); ax.tick_params(labelsize=8); ax.legend(fontsize=7.5, frameon=False, loc="upper right")
ax.text(0.02, 0.98, "B", transform=ax.transAxes, fontsize=12, weight="bold", va="top")
fig.savefig(out / "surrogate_placement.png", dpi=200); plt.close(fig)
