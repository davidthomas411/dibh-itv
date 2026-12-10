"""Gating-window view: lung shift per mm of chest surface shift.

Surface = lower midline chest (closest to a marker block or SGRT region).
For each pair and lobe group: head-foot and 3D lung shift per mm of surface
shift, the internal window implied by a 3 mm surface window, and the surface
window needed to hold the lung within 5 mm. Assumes the ratio measured between
end expiration and full inspiration applies to a small window.

Usage: python scripts/shift_per_mm.py results_dir
"""
import sys, glob
import numpy as np, pandas as pd
R = sys.argv[1]
p = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/points/*_points_abs.csv")])
roi = pd.read_csv(f"{R}/surface_regions_by_pair.csv").set_index("case")
g = p.groupby(["case", "lobe"]).agg(n=("si_mm", "size"), si=("si_mm", "mean"), ap=("ap_mm", "mean"), lr=("lr_mm", "mean")).reset_index()
g = g[g.n >= 20]
g["region"] = np.where(g.lobe.str.contains("lower"), "lower lobes", np.where(g.lobe.str.contains("upper"), "upper lobes", "middle lobe"))
h = g.groupby(["case", "region"]).agg(si=("si", "mean"), ap=("ap", "mean"), lr=("lr", "mean")).reset_index()
h["skin"] = h.case.map(roi.lower_midline)
h["d3"] = np.sqrt(h.si ** 2 + h.ap ** 2 + h.lr ** 2)
n_all = h.case.nunique()
h = h.dropna(subset=["skin"])
n_skin = h.case.nunique()
h = h[h.skin >= 3]
h["si_per_mm"], h["ap_per_mm"], h["d3_per_mm"] = h.si / h.skin, h.ap / h.skin, h.d3 / h.skin
h.to_csv(f"{R}/shift_per_mm_skin.csv", index=False)
print(f"pairs {n_all}; with lower midline skin in view {n_skin}; with skin shift >= 3 mm {h.case.nunique()}")
rows = []
for r, gg in h.groupby("region"):
    for name, col in (("head-foot", "si_per_mm"), ("3D", "d3_per_mm"), ("front-back", "ap_per_mm")):
        s = gg[col]
        rows.append(dict(region=r, axis=name, n=len(s), median=s.median(), q25=s.quantile(.25), q75=s.quantile(.75),
                         min=s.min(), max=s.max(), internal_for_3mm_median=3 * s.median(), internal_for_3mm_q75=3 * s.quantile(.75),
                         internal_for_3mm_max=3 * s.max(), surface_for_5mm_median=5 / s.median(), surface_for_5mm_q75=5 / s.quantile(.75)))
t = pd.DataFrame(rows); t.to_csv(f"{R}/gating_window_table.csv", index=False)
pd.set_option("display.width", 250); print(t.round(1).to_string(index=False))
print("skin shift, lower midline, mm: median %.1f, range %.1f to %.1f" % (h.groupby("case").skin.first().median(), h.skin.min(), h.skin.max()))
