"""Organ shifts for real pairs from TotalSegmentator mask folders.

Usage: python scripts/pilot_organs.py scans_dir seg_dir out_dir case_001 ...
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.organs import load_mask_folder, organ_table, organ_shifts

scans_dir, seg_dir, out_dir, cases = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
out_dir.mkdir(parents=True, exist_ok=True)
SHOW = {"heart": "#C0561F", "aorta": "#B3261E", "esophagus": "#2E7D5B", "trachea": "#6B4C9A",
        "liver": "#1F4E79", "lung_lower_lobe_right": "#8FBCE6", "lung_lower_lobe_left": "#8FBCE6"}
rows = []
fig, axes = plt.subplots(len(cases), 2, figsize=(7, 2.6 * len(cases)), squeeze=False)
for r, case in enumerate(cases):
    tabs = {}
    for c, ph in enumerate(("insp", "exp")):
        img = sitk.DICOMOrient(sitk.ReadImage(str(scans_dir / f"{case}_{ph}.nii.gz")), "LPS")
        sx, sy, sz = img.GetSpacing(); ox, oy, oz = img.GetOrigin()
        masks = load_mask_folder(seg_dir / f"{case}_{ph}")
        tabs[ph] = organ_table(masks, (sz, sy, sx), (oz, oy, ox))
        hu = sitk.GetArrayFromImage(img)
        k = int(round((tabs[ph]["heart"]["y"] - oy) / sy)) if "heart" in tabs[ph] else hu.shape[1] // 2
        ax = axes[r, c]
        ax.imshow(hu[::-1, k, :], cmap="gray", vmin=-1000, vmax=300, aspect=sz / sx)
        for name, col in SHOW.items():
            if name in masks and masks[name][:, k, :].any():
                ax.contour(masks[name][::-1, k, :], levels=[0.5], colors=col, linewidths=0.9)
        ax.set_title(f"{case} {ph}, coronal through heart", fontsize=9, loc="left"); ax.axis("off")
    sh = organ_shifts(tabs["insp"], tabs["exp"])
    n_ref = sh.pop("n_vertebrae_ref")
    organs = sorted({k[4:].rsplit("_", 2)[0] for k in sh if k.endswith("_si_mm")})
    for o in organs:
        rows.append(dict(case=case, organ=o, si_mm=sh[f"org_{o}_si_mm"], ap_mm=sh[f"org_{o}_ap_mm"],
                         lr_mm=sh[f"org_{o}_lr_mm"], d3_mm=sh[f"org_{o}_3d_mm"], n_vertebrae_ref=n_ref))
    cut = sorted(k[4:-4] for k in sh if k.endswith("_cut"))
    print(case, "spine reference vertebrae:", n_ref, "| organs complete in both scans:", len(organs),
          "| cut off:", len(cut), flush=True)
    print("   complete:", ", ".join(organs))
fig.tight_layout(); fig.savefig(out_dir / "organ_overlays.png", dpi=110)
df = pd.DataFrame(rows); df.to_csv(out_dir / "organ_shifts.csv", index=False)
if len(df):
    print(df.pivot(index="organ", columns="case", values="si_mm").round(1).to_string())
