"""Refine an existing deformation field with ConvexAdam (MIND features, discrete search, Adam instance optimisation), on CPU.

The inspiration scan is first warped with the existing field; ConvexAdam estimates the residual; the two are composed.
Writes <case>_dvf_ca.npy, same layout as <case>_dvf.npy: (z, y, x, [dx, dy, dz]) mm on the expiration grid.

Usage: python scripts/refine_convexadam.py scans_dir lungmask_dir points_dir case
"""
import sys, time, os, tempfile
from pathlib import Path
import numpy as np, SimpleITK as sitk, torch
from scipy import ndimage as ndi
from convexAdam.convex_adam_MIND import convex_adam_pt
scans, lms, pdir, c = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
SIN, SOUT = (sys.argv[5], sys.argv[6]) if len(sys.argv) > 6 else ("dvf", "dvf_ca")
GS, HW = (int(sys.argv[7]), int(sys.argv[8])) if len(sys.argv) > 8 else (4, 6)
torch.set_num_threads(2); t0 = time.time()
ex = sitk.ReadImage(str(scans / f"{c}_exp.nii.gz"), sitk.sitkFloat32); ih = sitk.ReadImage(str(scans / f"{c}_insp.nii.gz"), sitk.sitkFloat32)
sx, sy, sz = ex.GetSpacing(); ox, oy, oz = ex.GetOrigin(); isx, isy, isz = ih.GetSpacing(); iox, ioy, ioz = ih.GetOrigin()
E, I = sitk.GetArrayFromImage(ex), sitk.GetArrayFromImage(ih)
rs = lambda p, ref: sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(str(p), sitk.sitkUInt8), ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
Le, Li = rs(lms / f"{c}_exp.nii.gz", ex), rs(lms / f"{c}_insp.nii.gz", ih)
dvf = np.zeros(E.shape + (3,), np.float32) if SIN == "none" else np.load(pdir / f"{c}_{SIN}.npy").astype(np.float32)
zz, yy, xx = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in E.shape], indexing="ij")


def sample(vol, f, order=1, cval=-1024.0):
    px, py, pz = ox + xx * sx + f[..., 0], oy + yy * sy + f[..., 1], oz + zz * sz + f[..., 2]
    return ndi.map_coordinates(vol, np.stack([(pz - ioz) / isz, (py - ioy) / isy, (px - iox) / isx]), order=order, mode="constant", cval=cval)


Iw = sample(I, dvf); Lw = sample(Li.astype(np.float32), dvf, order=0, cval=0) > 0.5
tmp = tempfile.mkdtemp()
w = np.nonzero(Le | Lw); bb = []
for ax_ in range(3):                                            # crop to the lungs plus a margin, even sizes
    a0 = max(0, int(w[ax_].min()) - 12); a1 = min(E.shape[ax_], int(w[ax_].max()) + 13); a1 -= (a1 - a0) % 2; bb.append(slice(a0, a1))
bb = tuple(bb)
def wmask(m, name):
    im = sitk.GetImageFromArray(ndi.binary_dilation(m, iterations=3)[bb].astype(np.uint8)); p = os.path.join(tmp, name); sitk.WriteImage(im, p); return p
cl = lambda a: np.clip(a, -1000, 500).astype(np.float32)
T = lambda a: torch.from_numpy(np.ascontiguousarray(cl(a).transpose(2, 1, 0)))      # (x, y, z), as the mask files are read
rc = convex_adam_pt(T(E[bb]), T(Iw[bb]), grid_sp=GS, disp_hw=HW, selected_niter=80, grid_sp_adam=2, ic=True,
                    use_mask=True, path_fixed_mask=wmask(Le, "f.nii.gz"), path_moving_mask=wmask(Lw | Le, "m.nii.gz"), dtype=torch.float32)
rc = np.ascontiguousarray(rc.astype(np.float32).transpose(2, 1, 0, 3))    # back to (z, y, x); components are voxels along (x, y, z)
r = np.zeros(E.shape + (3,), np.float32); r[bb] = rc
rmm = np.stack([r[..., 0] * sx, r[..., 1] * sy, r[..., 2] * sz], -1)      # -> (dx, dy, dz) mm
idx = np.stack([zz + r[..., 2], yy + r[..., 1], xx + r[..., 0]])
tot = np.stack([rmm[..., k] + ndi.map_coordinates(dvf[..., k], idx, order=1, mode="nearest") for k in range(3)], -1)
np.save(pdir / f"{c}_{SOUT}.npy", tot.astype(np.float16))
print(c, "refined in", round(time.time() - t0), "s; residual in lung median", round(float(np.median(np.linalg.norm(rmm, axis=-1)[Le])), 2), "mm", flush=True)
