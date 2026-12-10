"""Write per-point files in absolute scanner coordinates (no spine reference).
Usage: python scripts/abs_points.py points_dir"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
pdir = Path(sys.argv[1])
for f in sorted(glob.glob(str(pdir / "*_summary.json"))):
    s = json.loads(Path(f).read_text()); c = s["case"]
    p = pd.read_csv(pdir / f"{c}_points.csv")
    p["si_mm"] -= s["spine_shift_z_mm"]; p["ap_mm"] -= s["spine_shift_y_mm"]
    p["skin_ap_mm"] -= s["spine_shift_y_mm"]; p["lr_mm"] += s["spine_shift_x_mm"]
    p["d3_mm"] = np.sqrt(p.si_mm ** 2 + p.ap_mm ** 2 + p.lr_mm ** 2)
    p.to_csv(pdir / f"{c}_points_abs.csv", index=False)
print("done")
