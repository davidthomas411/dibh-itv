"""Threshold-based field of view, body and lung masks. No trained model."""
import numpy as np
from scipy import ndimage as ndi


def _disk(radius_px):
    r = max(1, int(round(radius_px)))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (yy * yy + xx * xx <= r * r)[None]


def fov_mask(hu):
    """Voxels inside the reconstructed field of view.

    Detects explicit padding (values at or below -1500 HU) and a constant
    value outside the inscribed circle. Otherwise the whole array is valid.
    """
    nz, ny, nx = hu.shape
    pad = hu <= -1500
    if pad.mean() > 0.005:
        return ~pad
    yy, xx = np.ogrid[:ny, :nx]
    r = min(ny, nx) / 2.0
    outside = (yy - (ny - 1) / 2) ** 2 + (xx - (nx - 1) / 2) ** 2 > r * r
    mid = hu[nz // 2]
    if outside.any() and float(mid[outside].std()) < 1.0:
        return np.broadcast_to(~outside, hu.shape).copy()
    return np.ones(hu.shape, bool)


def fov_edge(valid):
    """Valid voxels on the in-plane boundary of the field of view."""
    er = ndi.binary_erosion(valid, structure=np.ones((1, 3, 3), bool), border_value=0)
    return valid & ~er


def body_mask(hu, valid, spacing):
    """Largest connected tissue object, holes filled slice by slice."""
    _, sy, sx = spacing
    m = (hu > -500) & valid
    m = ndi.binary_opening(m, structure=_disk(3.0 / min(sy, sx)))
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    out = np.zeros_like(m)
    for k in range(m.shape[0]):
        out[k] = ndi.binary_fill_holes(m[k])
    return out


def lung_masks(hu, body, valid, spacing, min_ml=100.0):
    """Right and left lung masks (patient right has the lower x index)."""
    sz, sy, sx = spacing
    air = (hu < -400) & body & valid
    air = ndi.binary_opening(air, structure=_disk(2.0 / min(sy, sx)))
    lab, n = ndi.label(air)
    if n == 0:
        return air, air.copy()
    vox_ml = sz * sy * sx / 1000.0
    sizes = ndi.sum(air, lab, index=np.arange(1, n + 1)) * vox_ml
    keep = np.isin(lab, 1 + np.flatnonzero(sizes >= min_ml))
    x_mid = int(round(np.nonzero(body)[2].mean()))
    right, left = keep.copy(), keep.copy()
    right[:, :, x_mid:] = False
    left[:, :, :x_mid] = False
    return right, left
