"""Measure one inhale/exhale pair and append a row to a CSV.

Usage:
  python scripts/run_pair.py ID inhale_ct exhale_ct inhale_seg exhale_seg out.csv

inhale_ct / exhale_ct: NIfTI file or DICOM folder.
inhale_seg / exhale_seg: TotalSegmentator output folder (one mask per organ).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.io import load_ct
from s2i.measures import analyse_scan, analyse_pair
from s2i.organs import load_mask_folder, organ_table, organ_shifts

sid, ct_i, ct_e, seg_i, seg_e, out = sys.argv[1:7]
scans, orgs = {}, {}
for key, ct_path, seg_path in (("inh", ct_i, seg_i), ("exh", ct_e, seg_e)):
    ct = load_ct(ct_path)
    masks = load_mask_folder(seg_path)
    scans[key] = analyse_scan(ct.hu, ct.spacing, heart_mask=masks.get("heart"))
    orgs[key] = organ_table(masks, ct.spacing)
row = analyse_pair(scans["inh"], scans["exh"])
row.pop("_bands")
row.update(organ_shifts(orgs["inh"], orgs["exh"]))
row = dict(subject=sid, **row)
df = pd.DataFrame([row])
df.to_csv(out, mode="a", header=not Path(out).exists(), index=False)
print(f"{sid}: {sum(k.endswith('_3d_mm') for k in row)} organs measured, "
      f"{sum(k.endswith('_cut') for k in row)} cut off by the scan range, "
      f"front skin truncated {row['qc_exh_front_skin_truncated_pct']:.1f}% (exhale)")
