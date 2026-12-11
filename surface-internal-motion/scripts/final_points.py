"""Per-location displacement from the best available deformation field, after the rigid lung-and-bone alignment.

For every case: displacement is read from <case>_dvf_ca3.npy (or <case>_dvf.npy until the refinement is done) at the stored
10 mm grid coordinates, the rigid translation is subtracted from lung and skin displacement, and the surrogates are read
from surrogate_by_pair.csv (sternum-based). Writes results/all_locations.parquet-like CSV and results/all_cases.csv.

Usage: python scripts/final_points.py
"""
import os, glob, json
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
P = "surface-internal-motion"
C = {"Learn2Reg": ("data/l2r_ds", f"{P}/results/learn2reg"), "DIR-Lab COPDgene": ("data/copd_ds", f"{P}/results/dirlab_copd"), "TCIA radiotherapy": ("data/vent_ds", f"{P}/results/ventilation")}
EXCLUDE = {"vent_02": "dataset note: very little motion between inhale and exhale", "vent_03": "dataset note: very little motion between inhale and exhale"}
locs, cases = [], []
for ds, (sc, R) in C.items():
    if not os.path.exists(f"{R}/rigid_ref.csv") or not os.path.exists(f"{R}/surrogate_by_pair.csv"): continue
    rig = pd.read_csv(f"{R}/rigid_ref.csv").set_index("case"); sur = pd.read_csv(f"{R}/surrogate_by_pair.csv").drop_duplicates("case").set_index("case")
    for f in sorted(glob.glob(f"{R}/points/*_points_abs.csv")):
        c = Path(f).name.replace("_points_abs.csv", "")
        if c not in rig.index or c not in sur.index: continue
        stage = "refined" if os.path.exists(f"{R}/points/{c}_dvf_ca3.npy") else "lung-shape stage"
        dvf = np.load(f"{R}/points/{c}_{'dvf_ca3' if stage == 'refined' else 'dvf'}.npy").astype(np.float32)
        ex = sitk.ReadImage(f"{sc}/{c}_exp.nii.gz"); sx, sy, sz = ex.GetSpacing(); ox, oy, oz = ex.GetOrigin()
        p = pd.read_csv(f, usecols=["lobe", "x_mm", "y_mm", "z_mm"])
        idx = np.stack([(p.z_mm - oz) / sz, (p.y_mm - oy) / sy, (p.x_mm - ox) / sx])
        d = np.stack([ndi.map_coordinates(dvf[..., k], idx, order=1, mode="nearest") for k in range(3)], 1) - rig.loc[c, ["tx", "ty", "tz"]].values.astype(float)
        p["lr_mm"], p["ap_mm"], p["cc_mm"] = d[:, 0], -d[:, 1], -d[:, 2]; p["d3_mm"] = np.linalg.norm(d, axis=1)
        p["case"] = c; p["dataset"] = ds
        p["group"] = np.where(p.lobe.str.contains("upper"), "upper lobes", np.where(p.lobe.str.contains("middle"), "middle lobe", "lower lobes"))
        mk, sf = sur.loc[c, "marker"] + rig.loc[c, "ty"], sur.loc[c, "surface"] + rig.loc[c, "ty"]
        S = json.load(open(f"{R}/points/{c}_summary.json"))
        rec = dict(case=c, dataset=ds, stage=stage, marker=mk, surface=sf, n_locations=len(p), volume_ratio=S["inhale_lung_ml"] / S["exhale_lung_ml"], excluded=EXCLUDE.get(c, ""))
        for g, q in p.groupby("group"):
            k = g.split()[0]; rec[f"cc_{k}"] = q.cc_mm.mean(); rec[f"ap_{k}"] = q.ap_mm.mean(); rec[f"d3_{k}"] = q.d3_mm.mean()
        cases.append(rec); p["marker"] = mk; locs.append(p)
A = pd.DataFrame(cases); A.to_csv(f"{P}/results/all_cases.csv", index=False)
L = pd.concat(locs, ignore_index=True); L.to_csv(f"{P}/results/all_locations.csv.gz", index=False)
print(A.groupby(["dataset", "stage"]).size().to_dict(), "| locations", len(L))
ok = A[(A.excluded == "") & (A.marker >= 3)]
for k in ("upper", "middle", "lower"):
    print(k, {ds: round(float((q[f"d3_{k}"] / q.marker).median()), 2) for ds, q in ok.groupby("dataset")}, "all", round(float((ok[f"d3_{k}"] / ok.marker).median()), 2))
print("usable cases (surrogate >= 3 mm, not excluded):", ok.groupby("dataset").size().to_dict(), "| marker median by dataset", A[A.excluded == ""].groupby("dataset").marker.median().round(1).to_dict())
