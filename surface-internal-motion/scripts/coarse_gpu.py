"""Coarse lung-shape registration on the GPU: the first stage of the registration, before ConvexAdam.

Signed distance maps of the two lung masks (clamped to +/-25 mm) are matched by mean squared difference with a smooth
displacement on a coarse control grid, optimised with Adam over three levels (control spacing 128, 64, 32 mm). Slices
within 12 mm of a cut plane of the first-scan lung are ignored. This replaces the elastix B-spline stage on distance maps.

Writes <case>_<out>.npy: (z, y, x, [dx, dy, dz]) mm on the grid of the first (exp) scan, mapping it to the second (insp).

Usage: python scripts/coarse_gpu.py scans_dir lungmask_dir points_dir case [out_name]
"""
import sys, time
from pathlib import Path
import numpy as np, SimpleITK as sitk, torch
import torch.nn.functional as F
scans, lms, pdir, c = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
out = sys.argv[5] if len(sys.argv) > 5 else "g0"; pdir.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t0 = time.time(); torch.manual_seed(0)
ex = sitk.ReadImage(str(scans / f"{c}_exp.nii.gz")); sx, sy, sz = ex.GetSpacing()
lm = lambda ph: sitk.Resample(sitk.ReadImage(str(lms / f"{c}_{ph}.nii.gz"), sitk.sitkUInt8), ex, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8) > 0
Le, Li = lm("exp"), lm("insp")                       # both on the grid of the first scan (same scanner frame)
sdm = lambda m: sitk.GetArrayFromImage(sitk.Clamp(sitk.SignedMaurerDistanceMap(m, insideIsPositive=True, squaredDistance=False, useImageSpacing=True), sitk.sitkFloat32, -25, 25))
le = sitk.GetArrayFromImage(Le) > 0; nz, ny, nx = le.shape
core = np.ones(le.shape, np.float32); k = int(round(12 / sz))
if le[0].any(): core[:k] = 0
if le[-1].any(): core[-k:] = 0
T = lambda a: torch.from_numpy(a)[None, None].to(dev)
size = [max(8, int(round(n * s / 6.0))) for n, s in ((nz, sz), (ny, sy), (nx, sx))]              # about 6 mm voxels
low = lambda a: F.interpolate(F.avg_pool3d(T(a), 3, 1, 1), size=size, mode="trilinear", align_corners=True)
Fx, Mv, W = low(sdm(Le)), low(sdm(Li)), low(core)
ext = np.array([(nz - 1) * sz, (ny - 1) * sy, (nx - 1) * sx])                                    # extent in mm along z, y, x
idn = F.affine_grid(torch.eye(3, 4, device=dev)[None], [1, 1] + size, align_corners=True)        # (..., [x, y, z]) in [-1, 1]
scale = torch.tensor([2 / ext[2], 2 / ext[1], 2 / ext[0]], device=dev, dtype=torch.float32)      # mm -> normalised, for (dx, dy, dz)


def dense(u):       # control-grid displacement (1, 3, d, h, w), mm -> smooth field at the working resolution
    return F.avg_pool3d(F.interpolate(u, size=size, mode="trilinear", align_corners=True), 3, 1, 1, count_include_pad=False)


u = None
for ctrl, sig, iters in ((128.0, 2, 150), (64.0, 1, 150), (32.0, 0, 200)):
    cs = [max(2, int(round(e / ctrl)) + 1) for e in ext]
    u = torch.zeros([1, 3] + cs, device=dev) if u is None else F.interpolate(u.detach(), size=cs, mode="trilinear", align_corners=True)
    u.requires_grad_(True); opt = torch.optim.Adam([u], lr=1.0)
    sm = (lambda a: F.avg_pool3d(a, 2 * sig + 1, 1, sig, count_include_pad=False)) if sig else (lambda a: a)
    f_, m_ = sm(Fx), sm(Mv)
    for it in range(iters):
        opt.zero_grad()
        d = dense(u); w = F.grid_sample(m_, idn + (d.permute(0, 2, 3, 4, 1) * scale), mode="bilinear", padding_mode="border", align_corners=True)
        reg = sum(((u[:, :, 1:] - u[:, :, :-1]) ** 2).mean() if ax == 0 else ((u[:, :, :, 1:] - u[:, :, :, :-1]) ** 2).mean() if ax == 1 else ((u[..., 1:] - u[..., :-1]) ** 2).mean() for ax in range(3))
        loss = (((f_ - w) ** 2) * W).sum() / W.sum() + 0.05 * reg * (32.0 / ctrl) ** 2
        loss.backward(); opt.step()
with torch.no_grad():
    full = F.interpolate(dense(u), size=[nz, ny, nx], mode="trilinear", align_corners=True)[0].permute(1, 2, 3, 0).cpu().numpy()
np.save(pdir / f"{c}_{out}.npy", full.astype(np.float16))
print(c, "coarse stage in", round(time.time() - t0, 1), "s; loss", round(float(loss), 2), "; displacement in lung median", round(float(np.median(np.linalg.norm(full, axis=-1)[le])), 1), "mm", flush=True)
