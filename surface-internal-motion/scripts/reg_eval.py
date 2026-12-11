"""Compare deformation fields of one pair without landmarks: lobe overlap and lung vessel distance after warping the
second scan with each field, and the difference between fields inside the lung.

Fields are <case>_<name>.npy in points_dir, (z, y, x, [dx, dy, dz]) mm on the grid of the first (exp) scan. "none" is no field.

Usage: python scripts/reg_eval.py scans_dir lungmask_dir seg_dir points_dir case name [name ...]
"""
import sys, json
from pathlib import Path
import numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi
scans, lms, seg, pdir = (Path(a) for a in sys.argv[1:5]); c = sys.argv[5]; names = sys.argv[6:]
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
ex = sitk.ReadImage(str(scans / f"{c}_exp.nii.gz"), sitk.sitkFloat32); ih = sitk.ReadImage(str(scans / f"{c}_insp.nii.gz"), sitk.sitkFloat32)
sx, sy, sz = ex.GetSpacing(); ox, oy, oz = ex.GetOrigin(); isx, isy, isz = ih.GetSpacing(); iox, ioy, ioz = ih.GetOrigin()
E, I = sitk.GetArrayFromImage(ex), sitk.GetArrayFromImage(ih)
rs = lambda p, ref: sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(str(p), sitk.sitkUInt8), ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
Le, Li = rs(lms / f"{c}_exp.nii.gz", ex) > 0, rs(lms / f"{c}_insp.nii.gz", ih) > 0
lab_e = np.zeros(E.shape, np.uint8); lab_i = np.zeros(I.shape, np.uint8)
for k, n in enumerate(LOBES, 1):
    lab_e[rs(seg / f"{c}_exp" / f"{n}.nii.gz", ex) > 0] = k; lab_i[rs(seg / f"{c}_insp" / f"{n}.nii.gz", ih) > 0] = k
zz, yy, xx = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in E.shape], indexing="ij")


def warp(vol, f):
    px, py, pz = ox + xx * sx + f[..., 0], oy + yy * sy + f[..., 1], oz + zz * sz + f[..., 2]
    return ndi.map_coordinates(vol, np.stack([(pz - ioz) / isz, (py - ioy) / isy, (px - iox) / isx]), order=0, mode="constant", cval=0)


ves = lambda hu, lung: ndi.binary_erosion(lung, iterations=2) & (hu > -500)
v_e, v_i = ves(E, Le), ves(I, Li).astype(np.uint8); core = ndi.binary_erosion(Le, iterations=4)
d_e = ndi.distance_transform_edt(~v_e, sampling=(sz, sy, sx)); out = {}; fields = {}
for n in names:
    f = np.zeros(E.shape + (3,), np.float32) if n == "none" else np.load(pdir / f"{c}_{n}.npy").astype(np.float32); fields[n] = f
    w = warp(v_i, f) > 0; d_w = ndi.distance_transform_edt(~w, sampling=(sz, sy, sx)); wl = warp(lab_i, f)
    dice = [2 * ((lab_e == k) & (wl == k)).sum() / ((lab_e == k).sum() + (wl == k).sum()) for k in range(1, 6) if (lab_e == k).sum() > 1000]
    gz, gy, gx = (np.gradient(f[..., k], sz, sy, sx) for k in (2, 1, 0))     # Jacobian determinant of x + u(x)
    J = (1 + gx[2]) * ((1 + gy[1]) * (1 + gz[0]) - gy[0] * gz[1]) - gx[1] * (gy[2] * (1 + gz[0]) - gy[0] * gz[2]) + gx[0] * (gy[2] * gz[1] - (1 + gy[1]) * gz[2])
    out[n] = dict(vessel_dist_mm=round(float(0.5 * (d_w[v_e & core].mean() + d_e[w & core].mean())), 3), lobe_dice_mean=round(float(np.mean(dice)), 4), lobe_dice_min=round(float(np.min(dice)), 4),
                  d3_lung_median_mm=round(float(np.median(np.linalg.norm(f, axis=-1)[Le])), 2), folding_pct=round(float(100 * (J[Le] <= 0).mean()), 3))
for n in names[1:]:
    d = np.linalg.norm(fields[n] - fields[names[0]], axis=-1)[core]
    out[n][f"diff_vs_{names[0]}_median_mm"] = round(float(np.median(d)), 2); out[n][f"diff_vs_{names[0]}_p95_mm"] = round(float(np.percentile(d, 95)), 2)
print(json.dumps({"case": c, **out}))
