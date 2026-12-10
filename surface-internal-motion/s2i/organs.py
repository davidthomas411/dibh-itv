"""Per-organ position from segmentation masks, and shift between two scans.

Masks can come from TotalSegmentator (a folder of <name>.nii.gz files, or a
multilabel file plus an id-to-name map) or any other source.

Organ shift is reported relative to the spine: the median shift of the
vertebra centroids present and complete in both scans is subtracted. This
removes couch position differences between the two breath-hold scans.
"""
import json
from pathlib import Path
import numpy as np

from .io import load_mask

SPINE_PREFIX = "vertebrae"


def load_mask_folder(folder) -> dict:
    out = {}
    for f in sorted(Path(folder).glob("*.nii*")):
        m = load_mask(f)
        if m.any():
            out[f.name.split(".")[0]] = m
    return out


def load_multilabel(path, label_json) -> dict:
    import SimpleITK as sitk
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    lab = sitk.GetArrayFromImage(img)
    names = {int(k): v for k, v in json.loads(Path(label_json).read_text()).items()}
    return {names[i]: lab == i for i in np.unique(lab) if i in names}


def organ_table(masks: dict, spacing, origin=(0.0, 0.0, 0.0)) -> dict:
    """name -> dict(z, y, x in mm, ml, cut)

    origin is the scanner position (z, y, x) of voxel 0, so that two scans
    taken in one session share a coordinate system.

    cut is True when the organ touches the first or last slice, so part of it
    lies outside the scan and its centroid is not usable.
    """
    sz, sy, sx = spacing
    out = {}
    for name, m in masks.items():
        zz, yy, xx = np.nonzero(m)
        if zz.size == 0:
            continue
        out[name] = dict(
            z=origin[0] + float(zz.mean()) * sz, y=origin[1] + float(yy.mean()) * sy,
            x=origin[2] + float(xx.mean()) * sx,
            ml=zz.size * sz * sy * sx / 1000.0,
            cut=bool(zz.min() == 0 or zz.max() == m.shape[0] - 1),
        )
    return out


def spine_shift(inh: dict, exh: dict):
    """Median vertebra centroid shift (inhale minus exhale), and count used."""
    d = [[inh[n][a] - exh[n][a] for a in "zyx"]
         for n in inh if n.startswith(SPINE_PREFIX) and n in exh
         and not inh[n]["cut"] and not exh[n]["cut"]]
    if not d:
        return None, 0
    return np.median(np.array(d), axis=0), len(d)


def organ_shifts(inh: dict, exh: dict) -> dict:
    """Shift of each organ on inhale relative to exhale, spine-referenced.

    Signs: si positive toward the feet, ap positive toward the front,
    lr positive toward the patient's left.
    """
    ref, n_vert = spine_shift(inh, exh)
    out = {"n_vertebrae_ref": n_vert}
    if ref is None:
        return out
    for name in inh:
        if name.startswith(SPINE_PREFIX) or name not in exh:
            continue
        if inh[name]["cut"] or exh[name]["cut"]:
            out[f"org_{name}_cut"] = True
            continue
        dz, dy, dx = (inh[name][a] - exh[name][a] - r for a, r in zip("zyx", ref))
        out[f"org_{name}_si_mm"] = -dz
        out[f"org_{name}_ap_mm"] = -dy
        out[f"org_{name}_lr_mm"] = dx
        out[f"org_{name}_3d_mm"] = float(np.sqrt(dz * dz + dy * dy + dx * dx))
    return out
