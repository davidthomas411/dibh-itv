"""Organ-by-surface table from a pairs CSV.

For each organ and axis:
  range_sd_mm      SD of the organ shift across subjects
  best_region, r   surface region with the strongest correlation
  residual_sd_mm   SD of the organ shift left after a linear model on the
                   midline surface regions, leave-one-subject-out
  explained        1 - residual variance / total variance

Usage: python scripts/trust_table.py pairs.csv out.csv
"""
import sys
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
out_path = sys.argv[2] if len(sys.argv) > 2 else "trust_table.csv"
surf = [c for c in df.columns if c.startswith("surf_") and df[c].notna().mean() >= 0.8]
model_cols = [c for c in surf if c.endswith("_midline_mm")]
rows = []
for c in [c for c in df.columns if c.startswith("org_") and c.endswith(("_si_mm", "_ap_mm", "_lr_mm"))]:
    d = df[[c] + surf].astype(float).dropna()
    if len(d) < 8:
        continue
    y = d[c].to_numpy()
    if y.std(ddof=1) < 0.05:
        continue
    rs = {s: np.corrcoef(d[s], y)[0, 1] for s in surf if d[s].std() > 0}
    best = max(rs, key=lambda k: abs(rs[k]))
    X = np.column_stack([np.ones(len(d))] + [d[m].to_numpy() for m in model_cols])
    res = np.empty(len(d))
    for i in range(len(d)):
        k = np.arange(len(d)) != i
        beta, *_ = np.linalg.lstsq(X[k], y[k], rcond=None)
        res[i] = y[i] - X[i] @ beta
    organ, axis = c[4:-3].rsplit("_", 1)
    rows.append(dict(organ=organ, axis=axis, n=len(d), range_sd_mm=y.std(ddof=1),
                     best_region=best[5:-3], r=rs[best], residual_sd_mm=res.std(ddof=1),
                     explained=1 - res.var(ddof=1) / y.var(ddof=1)))
t = pd.DataFrame(rows).sort_values(["axis", "residual_sd_mm"])
t.to_csv(out_path, index=False)
print("surface regions used in the model:", [m[5:-3] for m in model_cols])
print(t.round(2).to_string(index=False))
