"""Per-scan geometry and per-pair displacement measures.

Frames
- z is reported in mm relative to the lung apex of each scan (negative is
  toward the feet). The apex is used because the two breath-hold scans of a
  pair can start at different table positions.
- Front-to-back chest thickness (anterior skin to posterior body surface) is
  used for surface displacement, so a table-height change between the two
  scans does not affect the result.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi

from .masks import fov_mask, fov_edge, body_mask, lung_masks

STRIPS_MM = {"midline": 0.0, "right": -70.0, "left": 70.0}
STRIP_HALF_WIDTH_MM = 20.0
# Bands as fractions of the exhale lung length below the apex, plus an
# abdominal band given in mm below the exhale lung base.
CHEST_BANDS = {"upper": (0.15, 0.40), "mid": (0.40, 0.70), "lower": (0.70, 1.00)}
ABDOMEN_BAND_MM = (10.0, 60.0)


@dataclass
class Scan:
    spacing: tuple
    z_apex: float                 # mm from slice 0
    z_mm: np.ndarray              # slice positions relative to apex
    x_mid: float                  # mm
    thickness: np.ndarray         # (z, x) mm, NaN where no body or truncated
    lung_ml: dict
    base_p50: dict                # per side, mm relative to apex
    lung_p5: dict                 # per side, mm relative to apex
    qc: dict = field(default_factory=dict)
    heart: dict = field(default_factory=dict)


def _first_true(mask, axis):
    idx = np.argmax(mask, axis=axis).astype(float)
    idx[~mask.any(axis=axis)] = np.nan
    return idx


def _last_true(mask, axis):
    n = mask.shape[axis]
    idx = n - 1 - np.argmax(np.flip(mask, axis=axis), axis=axis).astype(float)
    idx[~mask.any(axis=axis)] = np.nan
    return idx


def _side_measures(lung, spacing):
    sz, sy, sx = spacing
    z_idx = np.nonzero(lung)[0]
    if z_idx.size == 0:
        return dict(ml=0.0, p5=np.nan, base=np.nan, apex=np.nan)
    area_cm2 = lung.sum(axis=(1, 2)) * sy * sx / 100.0
    apex = float(np.flatnonzero(area_cm2 > 4.0).max()) * sz
    p5 = float(np.percentile(z_idx, 5)) * sz
    # Lung base: lowest lung voxel in each front-back/left-right column,
    # taken over the central part of the mid-height lung outline.
    lo, hi = np.percentile(z_idx, [40, 60]).astype(int)
    foot = lung[lo:hi + 1].any(axis=0)
    foot = ndi.binary_erosion(foot, iterations=max(1, int(round(12.0 / min(sy, sx)))))
    base = _first_true(lung, axis=0)
    vals = base[foot & ~np.isnan(base)]
    base_p50 = float(np.median(vals)) * sz if vals.size else np.nan
    ml = float(lung.sum()) * sz * sy * sx / 1000.0
    return dict(ml=ml, p5=p5, base=base_p50, apex=apex)


def analyse_scan(hu, spacing, heart_mask=None) -> Scan:
    sz, sy, sx = spacing
    valid = fov_mask(hu)
    edge = fov_edge(valid)
    body = body_mask(hu, valid, spacing)
    right, left = lung_masks(hu, body, valid, spacing)

    ant = _first_true(body, axis=1)          # (z, x) row index of front skin
    post = _last_true(body, axis=1)
    has = ~np.isnan(ant)
    zz, xx = np.nonzero(has)
    ant_on_edge = np.zeros_like(has)
    ant_on_edge[zz, xx] = edge[zz, ant[zz, xx].astype(int), xx]
    thickness = (post - ant) * sy
    thickness[ant_on_edge] = np.nan

    r, l = _side_measures(right, spacing), _side_measures(left, spacing)
    z_apex = np.nanmax([r["apex"], l["apex"]])
    z_mm = np.arange(hu.shape[0]) * sz - z_apex
    x_mid = float(np.nonzero(body)[2].mean()) * sx

    # Field-of-view checks
    touching = (body & edge).any(axis=(1, 2))
    lung_rows = (right | left).any(axis=(1, 2))
    lowest_base = np.nanmin([r["p5"], l["p5"]])
    qc = dict(
        slices_body_touches_fov_pct=100.0 * touching.mean(),
        lung_slices_body_touches_fov_pct=100.0 * touching[lung_rows].mean() if lung_rows.any() else np.nan,
        front_skin_truncated_pct=100.0 * ant_on_edge[has].mean(),
        scan_below_lung_base_mm=float(lowest_base),   # distance from slice 0
        scan_length_mm=hu.shape[0] * sz,
    )

    heart = {}
    if heart_mask is not None and heart_mask.any():
        hz, hy, hx = np.nonzero(heart_mask)
        heart["centroid_z"] = float(hz.mean()) * sz - z_apex
        heart["centroid_y"] = float(hy.mean()) * sy
        # Smallest front-to-back gap between heart and front skin
        h_front = _first_true(heart_mask, axis=1)
        gap = (h_front - ant) * sy
        heart["min_skin_gap_mm"] = float(np.nanmin(gap))

    return Scan(spacing, float(z_apex), z_mm, x_mid, thickness,
                dict(right=r["ml"], left=l["ml"]),
                dict(right=r["base"] - z_apex, left=l["base"] - z_apex),
                dict(right=r["p5"] - z_apex, left=l["p5"] - z_apex),
                qc, heart)


def band_ranges(exh: Scan):
    """Band z-ranges in mm relative to the apex, defined on the exhale scan."""
    base = np.nanmean([exh.base_p50["right"], exh.base_p50["left"]])   # negative
    length = -base
    bands = {k: (-b * length, -a * length) for k, (a, b) in CHEST_BANDS.items()}
    bands["abdomen"] = (base - ABDOMEN_BAND_MM[1], base - ABDOMEN_BAND_MM[0])
    return bands


def _band_strip_mean(scan: Scan, zr, x_off):
    sx = scan.spacing[2]
    zsel = (scan.z_mm >= zr[0]) & (scan.z_mm <= zr[1])
    x_mm = np.arange(scan.thickness.shape[1]) * sx - scan.x_mid
    xsel = np.abs(x_mm - x_off) <= STRIP_HALF_WIDTH_MM
    want = (zr[1] - zr[0]) / scan.spacing[0]
    if zsel.sum() < 0.8 * want or not xsel.any():
        return np.nan, 0.0
    block = scan.thickness[np.ix_(zsel, xsel)]
    cover = float(np.isfinite(block).mean())
    return (float(np.nanmean(block)) if cover > 0 else np.nan), cover


def analyse_pair(inh: Scan, exh: Scan, min_cover=0.8) -> dict:
    """Inhale minus exhale. Positive surface value: chest thicker on inhale.
    Positive diaphragm value: lung base lower on inhale."""
    out = {}
    bands = band_ranges(exh)
    for bname, zr in bands.items():
        for sname, x_off in STRIPS_MM.items():
            ti, ci = _band_strip_mean(inh, zr, x_off)
            te, ce = _band_strip_mean(exh, zr, x_off)
            ok = min(ci, ce) >= min_cover
            out[f"surf_{bname}_{sname}_mm"] = ti - te if ok else np.nan
            out[f"cover_{bname}_{sname}"] = min(ci, ce)
    for side in ("right", "left"):
        out[f"base_descent_{side}_mm"] = exh.base_p50[side] - inh.base_p50[side]
        out[f"lung_p5_descent_{side}_mm"] = exh.lung_p5[side] - inh.lung_p5[side]
        out[f"lung_ml_inh_{side}"] = inh.lung_ml[side]
        out[f"lung_ml_exh_{side}"] = exh.lung_ml[side]
    for k in inh.qc:
        out[f"qc_inh_{k}"] = inh.qc[k]
        out[f"qc_exh_{k}"] = exh.qc[k]
    if inh.heart and exh.heart:
        out["heart_descent_mm"] = exh.heart["centroid_z"] - inh.heart["centroid_z"]
        out["heart_skin_gap_inh_mm"] = inh.heart["min_skin_gap_mm"]
        out["heart_skin_gap_exh_mm"] = exh.heart["min_skin_gap_mm"]
    out["_bands"] = bands
    return out
