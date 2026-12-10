"""External surrogate against internal lung motion, for two surrogate types.

marker  single tracked point: 30 x 30 mm patch on the anterior chest at the
        midline, at the most inferior imaged level (closest to a marker block)
surface surface region: anterior chest within 100 mm of the midline, whole
        imaged length (SGRT region of interest)
Surrogate signal = anteroposterior skin displacement, exhale to inhale, mm.
Internal = mean lung tissue displacement per lobe group (3D and craniocaudal).
Endpoint: internal displacement when the surrogate moves 3 mm or 5 mm.

Usage: python scripts/surrogate_table.py scans_dir results_dir
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
import SimpleITK as sitk
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, fov_edge, body_mask
from s2i.measures import _first_true

scans, R = Path(sys.argv[1]), Path(sys.argv[2])
SEG = Path(sys.argv[3]) if len(sys.argv) > 3 else None      # segmentation folders; the sternum sets the surrogate positions


def skin_map(path):
    img = sitk.ReadImage(str(path), sitk.sitkFloat32); hu = sitk.GetArrayFromImage(img)
    sx, sy, sz = img.GetSpacing(); ox, oy, oz = img.GetOrigin()
    valid = fov_mask(hu); edge = fov_edge(valid); body = body_mask(hu, valid, (sz, sy, sx))
    ant = _first_true(body, 1); has = ~np.isnan(ant)
    a, b = np.nonzero(has); cut = np.zeros_like(has); cut[a, b] = edge[a, ant[a, b].astype(int), b]
    y = oy + ant * sy; y[cut] = np.nan
    return y, oz + np.arange(hu.shape[0]) * sz, ox + np.arange(hu.shape[2]) * sx, ox + np.nonzero(body)[2].mean() * sx


rows = []
for f in sorted(glob.glob(str(R / "points" / "*_points_abs.csv"))):
    case = Path(f).name.replace("_points_abs.csv", "")
    ye, ze, xe, xmid = skin_map(scans / f"{case}_exp.nii.gz")
    yi, zi, xi, _ = skin_map(scans / f"{case}_insp.nii.gz")
    # inhale skin sampled at the exhale grid (same scanner frame)
    kz = np.clip(np.round((ze - zi[0]) / (zi[1] - zi[0])).astype(int), 0, len(zi) - 1)
    kx = np.clip(np.round((xe - xi[0]) / (xi[1] - xi[0])).astype(int), 0, len(xi) - 1)
    d = -(yi[np.ix_(kz, kx)] - ye)                      # anterior displacement, mm
    zsel = (ze >= ze[0] + 10) & (ze <= ze[-1] - 10); zmk = (ze >= ze[0] + 10) & (ze <= ze[0] + 40); how = "lowest slices"
    st_f = None if SEG is None else SEG / f"{case}_exp" / "sternum.nii.gz"
    if st_f is not None and st_f.exists():
        st = sitk.GetArrayFromImage(sitk.ReadImage(str(st_f))) > 0
        zs_ = np.nonzero(st.any(axis=(1, 2)))[0]
        if len(zs_) * (ze[1] - ze[0]) >= 60:                 # at least 60 mm of sternum in the scan
            xmid = xe[0] + np.nonzero(st)[2].mean() * (xe[1] - xe[0]); z_lo, z_hi = ze[zs_[0]], ze[zs_[-1]]
            zmk = (ze >= z_lo - 15) & (ze <= z_lo + 15); zsel = (ze >= z_lo) & (ze <= z_hi); how = "sternum"
    marker = d[np.ix_(zmk, np.abs(xe - xmid) <= 15)]
    surface = d[np.ix_(zsel, np.abs(xe - xmid) <= 100)]
    p = pd.read_csv(f)
    p["group"] = np.where(p.lobe.str.contains("lower"), "lower lobes", np.where(p.lobe.str.contains("upper"), "upper lobes", "middle lobe"))
    for g, q in p.groupby("group"):
        if len(q) < 40:
            continue
        cc, ap, lr = q.si_mm.mean(), q.ap_mm.mean(), q.lr_mm.mean()
        rows.append(dict(case=case, group=g, cc=cc, ap=ap, lr=lr, d3=float(np.sqrt(cc ** 2 + ap ** 2 + lr ** 2)),
                         marker=float(np.nanmean(marker)) if np.isfinite(marker).mean() > 0.8 else np.nan,
                         surface=float(np.nanmean(surface)) if np.isfinite(surface).mean() > 0.8 else np.nan, how=how))
t = pd.DataFrame(rows); t.to_csv(R / "surrogate_by_pair.csv", index=False)
one = t.drop_duplicates("case")
print("pairs", one.case.nunique(), "| marker usable", one.marker.notna().sum(), "| surface usable", one.surface.notna().sum())
for s in ("marker", "surface"):
    print(f"{s} displacement mm: median {one[s].median():.1f}, IQR {one[s].quantile(.25):.1f} to {one[s].quantile(.75):.1f}, range {one[s].min():.1f} to {one[s].max():.1f}; n >= 3 mm: {(one[s] >= 3).sum()}")
both = one.dropna(subset=["marker", "surface"])
print("marker vs surface displacement: r = %.2f, median ratio marker/surface = %.2f" % (np.corrcoef(both.marker, both.surface)[0, 1], (both.marker / both.surface).median()))
out = []
for s in ("marker", "surface"):
    u = t.dropna(subset=[s]); u = u[u[s] >= 3]
    for g, q in u.groupby("group"):
        f3, fc = q.d3 / q[s], q.cc / q[s]
        row = dict(surrogate=s, group=g, n=len(q), r_cc=np.corrcoef(q[s], q.cc)[0, 1], r_ap=np.corrcoef(q[s], q.ap)[0, 1],
                   factor_median=f3.median(), factor_p90=f3.quantile(.9), factor_min=f3.min(), factor_max=f3.max(),
                   cc_factor_median=fc.median())
        for w in (3, 5):
            row[f"int_{w}mm_median"] = w * f3.median(); row[f"int_{w}mm_p90"] = w * f3.quantile(.9)
            row[f"pct_within5_{w}mm"] = 100 * (w * f3 <= 5).mean()
        out.append(row)
o = pd.DataFrame(out); o.to_csv(R / "surrogate_window_table.csv", index=False)
pd.set_option("display.width", 250); print(o.round(2).to_string(index=False))
