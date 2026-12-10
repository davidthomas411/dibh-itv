"""First-pass checks on real inhale/exhale pairs, no organ masks needed.

Uses scanner coordinates (image origin) to place both scans on one z axis.
Per scan: z coverage and how much skin is outside the field of view.
Per pair: change in front-to-back chest thickness over the z range both
scans cover, in three equal z thirds, at midline, right and left.

Usage: python scripts/pilot_qc.py scans_dir out_dir case_001 case_002 ...
       (expects <case>_insp.nii.gz and <case>_exp.nii.gz)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.io import load_ct
from s2i.masks import fov_mask, fov_edge, body_mask, lung_masks
from s2i.measures import _first_true, _last_true, STRIPS_MM, STRIP_HALF_WIDTH_MM

scans_dir, out_dir, cases = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
out_dir.mkdir(parents=True, exist_ok=True)


import os
STEP = int(os.environ.get('S2I_STEP', '4'))


def scan_geometry(path, step=STEP):
    ct = load_ct(path)
    hu, (sz, sy, sx) = ct.hu[::step], ct.spacing          # every 4th slice is enough here
    sz *= step
    valid = fov_mask(hu)
    edge = fov_edge(valid)
    body = body_mask(hu, valid, (sz, sy, sx))
    right, left = lung_masks(hu, body, valid, (sz, sy, sx))
    lung = right | left
    ant, post = _first_true(body, 1), _last_true(body, 1)
    has = ~np.isnan(ant)
    zz, xx = np.nonzero(has)
    ant_edge = np.zeros_like(has); post_edge = np.zeros_like(has)
    ant_edge[zz, xx] = edge[zz, ant[zz, xx].astype(int), xx]
    post_edge[zz, xx] = edge[zz, post[zz, xx].astype(int), xx]
    thick = (post - ant) * sy
    thick[ant_edge | post_edge] = np.nan
    z = ct.origin_z + np.arange(hu.shape[0]) * sz
    x_mid = float(np.nonzero(body)[2].mean()) * sx
    lung_rows = lung.any(axis=(1, 2))
    lung_z = z[lung_rows]
    side = (body & edge)
    # skin perimeter outside the field of view, per slice
    perim = body & ~np.stack([np.pad(b, 1)[1:-1, 1:-1] & np.pad(b, 1)[:-2, 1:-1] & np.pad(b, 1)[2:, 1:-1]
                              & np.pad(b, 1)[1:-1, :-2] & np.pad(b, 1)[1:-1, 2:] for b in body])
    frac_cut = (perim & edge).sum(axis=(1, 2)) / np.maximum(perim.sum(axis=(1, 2)), 1)
    info = dict(
        z_min=float(z[0]), z_max=float(z[-1]), length_mm=float(z[-1] - z[0] + sz),
        fov_mm=hu.shape[2] * sx,
        lung_top_in_scan=bool(not lung_rows[-1]), lung_bottom_in_scan=bool(not lung_rows[0]),
        lung_ml=float(lung.sum()) * sz * sy * sx / 1000,
        slices_skin_touching_fov_pct=100 * float(side.any(axis=(1, 2)).mean()),
        skin_perimeter_outside_fov_pct=100 * float(frac_cut.mean()),
        front_skin_outside_fov_pct=100 * float(ant_edge[has].mean()),
        back_surface_outside_fov_pct=100 * float(post_edge[has].mean()),
        below_lung_mm=float(lung_z.min() - z[0]) if lung_rows.any() and not lung_rows[0] else 0.0,
    )
    mid = hu[hu.shape[0] // 2]
    return info, dict(z=z, thick=thick, x_mid=x_mid, sx=sx, ant=ant * sy, mid=mid,
                      body_mid=body[hu.shape[0] // 2], spacing=(sy, sx))


rows, pair_rows = [], []
fig, axes = plt.subplots(len(cases), 2, figsize=(7, 3.4 * len(cases)), squeeze=False)
for r, case in enumerate(cases):
    g = {}
    for c, ph in enumerate(("insp", "exp")):
        info, geo = scan_geometry(scans_dir / f"{case}_{ph}.nii.gz")
        rows.append(dict(case=case, phase=ph, **info))
        g[ph] = geo
        ax = axes[r, c]
        ax.imshow(geo["mid"], cmap="gray", vmin=-1000, vmax=300)
        ax.contour(geo["body_mid"], levels=[0.5], colors="#C0561F", linewidths=0.8)
        ax.set_title(f"{case} {ph}, mid slice", fontsize=10, loc="left"); ax.axis("off")
        print(case, ph, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in info.items()}, flush=True)
    # overlap slab in scanner z, split in thirds (top third is nearest the head)
    lo = max(g["insp"]["z"][0], g["exp"]["z"][0]); hi = min(g["insp"]["z"][-1], g["exp"]["z"][-1])
    pr = dict(case=case, overlap_mm=hi - lo)
    edges = np.linspace(lo, hi, 4)
    for b, name in enumerate(("lower_third", "mid_third", "upper_third")):
        for sname, xo in STRIPS_MM.items():
            vals = {}
            for ph in ("insp", "exp"):
                q = g[ph]
                zsel = (q["z"] >= edges[b]) & (q["z"] <= edges[b + 1])
                xm = np.arange(q["thick"].shape[1]) * q["sx"] - q["x_mid"]
                xsel = np.abs(xm - xo) <= STRIP_HALF_WIDTH_MM
                blk = q["thick"][np.ix_(zsel, xsel)]
                vals[ph] = (np.nanmean(blk), np.isfinite(blk).mean()) if np.isfinite(blk).any() else (np.nan, 0.0)
            ok = min(vals["insp"][1], vals["exp"][1]) >= 0.8
            pr[f"thickness_change_{name}_{sname}_mm"] = vals["insp"][0] - vals["exp"][0] if ok else np.nan
    pair_rows.append(pr)
fig.tight_layout(); fig.savefig(out_dir / "mid_slices.png", dpi=110)
pd.DataFrame(rows).to_csv(out_dir / "scan_qc.csv", index=False)
pd.DataFrame(pair_rows).to_csv(out_dir / "pair_surface.csv", index=False)
print(pd.DataFrame(pair_rows).round(1).T.to_string())
