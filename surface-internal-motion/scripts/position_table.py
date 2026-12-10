"""Site-by-site table across pairs, from the per-point files.

For each lobe and depth class (within 15 mm of the lung boundary, or deeper):
  n            pairs with at least 20 points in that zone
  mean, sd     displacement between exhale and inhale, per axis, mm
  r            correlation across pairs with front skin displacement
  resid_sd     SD left after a linear fit on front skin displacement,
               leave-one-pair-out, mm
  resid_3d     the three axes combined, mm
Front skin displacement is the pair's mean anterior skin shift over the
columns above its lung points, spine-referenced.

Usage: python scripts/position_table.py points_dir out_dir
"""
import sys, json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 250)
VESSEL_LIMIT_MM = float('inf')   # no pair is left out; vessel distance is reported as measurement uncertainty
src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pts = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(src / "*_points_abs.csv")))], ignore_index=True)
summ = pd.DataFrame([json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(src / "*_summary.json")))])
summ["pass"] = summ.vessel_dist_after_mm <= VESSEL_LIMIT_MM
summ.to_csv(out / "registration_qc.csv", index=False)
n_all = len(summ)
pts = pts[pts.case.isin(summ.case[summ["pass"]])]
print(f"pairs: {n_all}, none excluded; vessel distance after registration: median {summ.vessel_dist_after_mm.median():.2f}, max {summ.vessel_dist_after_mm.max():.2f} mm")
pts["depth"] = np.where(pts.depth_mm < 15, "outer", "inner")
case_skin = pts.groupby("case").skin_ap_mm.mean().rename("skin")
case_skin_cov = pts.groupby("case").skin_ap_mm.apply(lambda s: s.notna().mean()).rename("skin_cover")


def loo_resid(x, y):
    r = np.empty(len(y))
    for i in range(len(y)):
        k = np.arange(len(y)) != i
        b = np.polyfit(x[k], y[k], 1)
        r[i] = y[i] - np.polyval(b, x[i])
    return r


def table(group_cols):
    z = pts.groupby(["case"] + group_cols).agg(n=("si_mm", "size"), si=("si_mm", "mean"), ap=("ap_mm", "mean"),
                                               lr=("lr_mm", "mean")).reset_index()
    z = z[z.n >= 20].merge(case_skin, on="case").merge(case_skin_cov, on="case")
    z = z[z.skin_cover >= 0.8]
    rows = []
    for key, g in z.groupby(group_cols):
        if len(g) < 8:
            continue
        row = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)), n=len(g))
        res2 = 0.0
        for ax in ("si", "ap", "lr"):
            y, x = g[ax].to_numpy(), g.skin.to_numpy()
            res = loo_resid(x, y)
            row[f"{ax}_mean"], row[f"{ax}_sd"] = y.mean(), y.std(ddof=1)
            row[f"{ax}_r"], row[f"{ax}_resid_sd"] = np.corrcoef(x, y)[0, 1], res.std(ddof=1)
            res2 += res.var(ddof=1)
        row["range_3d_sd"] = float(np.sqrt(sum(g[a].var(ddof=1) for a in ("si", "ap", "lr"))))
        row["resid_3d"] = float(np.sqrt(res2))
        rows.append(row)
    return pd.DataFrame(rows), z


by_lobe, zl = table(["lobe"])
by_zone, _ = table(["lobe", "depth"])
by_lobe.to_csv(out / "site_table_lobe.csv", index=False)
by_zone.to_csv(out / "site_table_lobe_depth.csv", index=False)
print("pairs:", pts.case.nunique(), "| points:", len(pts), "| pairs with front skin usable:", int((case_skin_cov >= 0.8).sum()))
print("front skin displacement across pairs, mm: mean %.1f, sd %.1f, range %.1f to %.1f"
      % (case_skin.mean(), case_skin.std(), case_skin.min(), case_skin.max()))
q = summ[summ["pass"]][[c for c in summ.columns if c.startswith(("vessel_dist", "dice_"))]]
print("vessel distance before/after, mm: %.2f (sd %.2f) / %.2f (sd %.2f)" % (
    q.vessel_dist_before_mm.mean(), q.vessel_dist_before_mm.std(), q.vessel_dist_after_mm.mean(), q.vessel_dist_after_mm.std()))
print("lobe Dice before/after: %.2f / %.2f" % (q.filter(like="dice_before").stack().mean(), q.filter(like="dice_after").stack().mean()))
print("register time s: %.0f" % summ.register_s.mean())
print(by_lobe.round(2).to_string(index=False))
print(by_zone[["lobe", "depth", "n", "si_mean", "ap_mean", "si_r", "ap_r", "range_3d_sd", "resid_3d"]].round(2).to_string(index=False))

# Figure: per-lobe displacement against front skin displacement, one dot per pair
lobes = [l for l in ["upper_lobe_right", "middle_lobe_right", "lower_lobe_right", "upper_lobe_left", "lower_lobe_left"] if l in set(zl.lobe)]
fig, axes = plt.subplots(2, len(lobes), figsize=(2.6 * len(lobes), 5.2), sharex=True, squeeze=False)
for j, lobe in enumerate(lobes):
    g = zl[zl.lobe == lobe]
    for i, (ax_name, lab, col) in enumerate((("ap", "front-back shift, mm", "#1F4E79"), ("si", "head-foot shift, mm", "#C0561F"))):
        ax = axes[i, j]
        ax.scatter(g.skin, g[ax_name], s=14, color=col)
        ax.axhline(0, color="#C9C9C9", lw=0.6)
        if i == 0: ax.set_title(lobe.replace("_", " "), fontsize=9, loc="left")
        if j == 0: ax.set_ylabel(lab, fontsize=9)
        if i == 1: ax.set_xlabel("front skin shift, mm", fontsize=9)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(out / "lobe_vs_skin.png", dpi=130)

# ---- surface region as a factor -----------------------------------------
# Front skin columns above the lung points, split by height within the scanned
# lung (upper / lower half) and by side-to-side position (within 40 mm of the
# midline, or lateral). Each region's mean skin shift is tested as the predictor.
cols = pts.dropna(subset=["skin_ap_mm"]).drop_duplicates(["case", "z_mm", "x_mm"]).copy()
gz = cols.groupby("case").z_mm
cols["zrel"] = (cols.z_mm - gz.transform("min")) / (gz.transform("max") - gz.transform("min"))
cols["xoff"] = cols.x_mm - cols.groupby("case").x_mm.transform("median")
cols["roi"] = np.where(cols.zrel > 0.5, "upper", "lower") + "_" + np.where(cols.xoff.abs() <= 40, "midline", "lateral")
roi = cols.pivot_table(index="case", columns="roi", values="skin_ap_mm", aggfunc="mean")
roi["whole"] = cols.groupby("case").skin_ap_mm.mean()
roi.to_csv(out / "surface_regions_by_pair.csv")
zr = zl.merge(roi, left_on="case", right_index=True)
rrows = []
for lobe, g in zr.groupby("lobe"):
    for region in roi.columns:
        gg = g.dropna(subset=[region])
        if len(gg) < 8:
            continue
        res2, tot2 = 0.0, 0.0
        row = dict(lobe=lobe, surface_region=region, n=len(gg))
        for ax in ("si", "ap", "lr"):
            y, x = gg[ax].to_numpy(), gg[region].to_numpy()
            res = loo_resid(x, y)
            row[f"{ax}_r"] = np.corrcoef(x, y)[0, 1]
            row[f"{ax}_slope"] = np.polyfit(x, y, 1)[0]
            res2 += res.var(ddof=1); tot2 += y.var(ddof=1)
        row["spread_3d"], row["resid_3d"] = float(np.sqrt(tot2)), float(np.sqrt(res2))
        rrows.append(row)
rt = pd.DataFrame(rrows)
rt.to_csv(out / "site_table_surface_region.csv", index=False)
print("\nsurface region shift across pairs, mm (mean, sd):")
print(roi.agg(["mean", "std"]).round(1).to_string())
print(rt.round(2).to_string(index=False))
