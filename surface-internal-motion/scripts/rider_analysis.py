"""RIDER Lung CT repeat breath-hold analysis. For each patient, after the rigid lung-and-bone alignment:
surrogate difference between the two breath-holds, lobe displacement from the deformation field, and tumor displacement
measured directly from the two tumor contours (no deformable registration) and from the deformation field at the tumor.

Usage: python scripts/rider_analysis.py out.csv
"""
import sys, os, glob, json
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
P = "surface-internal-motion"; R = f"{P}/results/rider"; sc = "data/rider_ds"
rig = pd.read_csv(f"{R}/rigid_ref.csv").set_index("case"); sur = pd.read_csv(f"{R}/surrogate_by_pair.csv").drop_duplicates("case").set_index("case")
tum = pd.read_csv(f"{R}/tumor.csv").set_index("case"); rows = []
for f in sorted(glob.glob(f"{R}/points/*_dvf_ca3.npy")):
    c = Path(f).name.replace("_dvf_ca3.npy", "")
    if c not in rig.index or c not in sur.index or not os.path.exists(f"{R}/points/{c}_points_abs.csv"): continue
    dvf = np.load(f).astype(np.float32); t = rig.loc[c, ["tx", "ty", "tz"]].values.astype(float)
    ex = sitk.ReadImage(f"{sc}/{c}_exp.nii.gz"); sx, sy, sz = ex.GetSpacing(); ox, oy, oz = ex.GetOrigin()
    p = pd.read_csv(f"{R}/points/{c}_points_abs.csv", usecols=["lobe", "x_mm", "y_mm", "z_mm"])
    samp = lambda x, y, z: np.stack([ndi.map_coordinates(dvf[..., k], np.stack([(np.atleast_1d(z) - oz) / sz, (np.atleast_1d(y) - oy) / sy, (np.atleast_1d(x) - ox) / sx]), order=1, mode="nearest") for k in range(3)], 1)
    d = samp(p.x_mm, p.y_mm, p.z_mm) - t; p["d3"] = np.linalg.norm(d, axis=1); p["cc"] = -d[:, 2]; p["ap"] = -d[:, 1]
    p["g"] = np.where(p.lobe.str.contains("upper"), "upper", np.where(p.lobe.str.contains("middle"), "middle", "lower"))
    S = json.load(open(f"{R}/points/{c}_summary.json"))
    row = dict(case=c, marker=sur.loc[c, "marker"] + t[1], surface=sur.loc[c, "surface"] + t[1], shift_mm=float(np.linalg.norm(t)), volume_ratio=S["inhale_lung_ml"] / S["exhale_lung_ml"], lung_d3_median=float(p.d3.median()))
    for g, q in p.groupby("g"): row[f"d3_{g}"] = q.d3.mean(); row[f"cc_{g}"] = q.cc.mean(); row[f"ap_{g}"] = q.ap.mean()
    if c in tum.index and pd.notna(tum.loc[c].get("x_exp")) and pd.notna(tum.loc[c].get("x_insp")):
        a = tum.loc[c, ["x_exp", "y_exp", "z_exp"]].values.astype(float); b = tum.loc[c, ["x_insp", "y_insp", "z_insp"]].values.astype(float)
        tf = json.load(open(f"{sc}/{c}_prealign.json")); E = sitk.Euler3DTransform(); E.SetComputeZYX(False); E.SetCenter(tf["center"]); E.SetRotation(*tf["euler"][:3]); E.SetTranslation(tf["euler"][3:])
        b = np.array(E.GetInverse().TransformPoint([float(v) for v in (b - np.array(tf["translation"]) - np.array(tf.get("init", [0, 0, 0])))]))   # second-scan centroid in the frame of the first scan after the bone alignment
        row["rotation_deg"] = float(np.degrees(np.linalg.norm(tf["euler"][:3])))
        dm = b - a - t; dr = samp(a[0], a[1], a[2])[0] - t
        j = np.argmin((p.x_mm - a[0]) ** 2 + (p.y_mm - a[1]) ** 2 + (p.z_mm - a[2]) ** 2)
        row.update(tumor_d3=float(np.linalg.norm(dm)), tumor_cc=-dm[2], tumor_ap=-dm[1], tumor_lr=dm[0], tumor_d3_field=float(np.linalg.norm(dr)), tumor_field_minus_contour=float(np.linalg.norm(dr - dm)),
                   tumor_lobe=p.g.iloc[j], tumor_dist_to_lung_point=float(np.sqrt(((p[["x_mm", "y_mm", "z_mm"]].values[j] - a) ** 2).sum())), tumor_ml=float(tum.loc[c, "vol_ml_exp"]))
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(sys.argv[1], index=False); pd.set_option("display.width", 260)
print(T[["case", "marker", "surface", "rotation_deg", "shift_mm", "volume_ratio", "lung_d3_median", "d3_upper", "d3_lower", "tumor_d3", "tumor_cc", "tumor_ap", "tumor_d3_field", "tumor_field_minus_contour", "tumor_lobe"]].round(1).to_string())
print("n", len(T), "| |marker| median", T.marker.abs().median().round(1), "max", T.marker.abs().max().round(1), "| tumor d3 median", T.tumor_d3.median().round(1), "p90", T.tumor_d3.quantile(.9).round(1), "max", T.tumor_d3.max().round(1))
