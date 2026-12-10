"""Run the pipeline on synthetic subjects and compare with the built-in motion.

Usage: python scripts/run_phantom.py [n_subjects] [out_dir]
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i import phantom as ph
from s2i.measures import analyse_scan, analyse_pair, STRIPS_MM, STRIP_HALF_WIDTH_MM
from s2i.organs import organ_table, organ_shifts

n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/phantom")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
modes = ["full", "lung_only", "small_fov"]
rows = []
for i in range(n):
    p = ph.draw_subject(rng)
    mode = modes[i % 3]
    scans, orgs = {}, {}
    for inhale in (True, False):
        hu, lab = ph.build(p, inhale, rng)
        hu, lab = ph.acquire(hu, lab, mode, rng)
        scans[inhale] = analyse_scan(hu, ph.VOX)
        orgs[inhale] = organ_table(ph.masks_from_labels(lab), ph.VOX)
    r = analyse_pair(scans[True], scans[False])
    r.update(organ_shifts(orgs[True], orgs[False]))
    bands = r.pop("_bands")
    row = dict(subject=i, mode=mode, **r)
    # Built-in values, averaged over the same bands and strips
    exh = scans[False]
    for b, (z0, z1) in bands.items():
        zs = np.arange(z0, z1, 0.5) + ph.Z_TOP          # apex-relative -> phantom z
        mean_rise = float(ph.rise(zs, p, True).mean())
        for s, xo in STRIPS_MM.items():
            xs = np.linspace(xo - STRIP_HALF_WIDTH_MM, xo + STRIP_HALF_WIDTH_MM, 41)
            row[f"true_surf_{b}_{s}_mm"] = mean_rise * float(np.sqrt(1 - (xs / ph.A_LAT) ** 2).mean())
    row["true_base_descent_right_mm"] = p["d_right"]
    row["true_base_descent_left_mm"] = p["d_left"]
    for name, mv in p["organs"].items():
        for ax in ("si", "ap", "lr"):
            row[f"true_org_{name}_{ax}_mm"] = mv[ax]
    rows.append(row)
    print(f"subject {i} {mode} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(out / "phantom_pairs.csv", index=False)

# Error summary: measured minus built-in
summ = []
for c in [c for c in df.columns if c.startswith("true_")]:
    m = c[5:]
    if m not in df:
        continue
    e = (df[m].astype(float) - df[c]).dropna()
    summ.append(dict(measure=m, n=len(e), n_missing=int(df[m].isna().sum()),
                     mean_error_mm=e.mean() if len(e) else np.nan,
                     sd_error_mm=e.std() if len(e) > 1 else np.nan,
                     max_abs_error_mm=e.abs().max() if len(e) else np.nan))
pd.DataFrame(summ).to_csv(out / "phantom_error_summary.csv", index=False)
print(pd.DataFrame(summ).round(2).to_string(index=False))
qc = df.groupby("mode")[[c for c in df.columns if "front_skin_truncated" in c or "lung_slices_body_touches" in c
                         or c.startswith("cover_abdomen_mid") or c == "n_vertebrae_ref"]].mean().round(1)
print(qc.T.to_string())
cut = df.groupby("mode")[[c for c in df.columns if c.endswith("_cut")]].count()
print(cut.to_string())
