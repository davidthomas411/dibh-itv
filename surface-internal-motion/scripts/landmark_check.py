"""Independent registration check from vessel branch points (no manual landmarks).

Branch points of the pulmonary vessel skeleton are found separately in the end-expiration and full-inspiration scans.
Each expiration branch point is mapped with the deformation vector field (DVF) and the distance to the nearest
inspiration branch point is recorded. The same distance without the DVF, and with the DVF of another patient
(null), give the reference levels. Also reports DVF magnitude at the branch points and the folding fraction.

Usage: python scripts/landmark_check.py scans_dir lungmask_dir points_dir out.csv
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

scans, lms, ptsdir = (Path(a) for a in sys.argv[1:4]); out = sys.argv[4]
K = np.ones((3, 3, 3))


def branch_points(case, ph):
    img = sitk.ReadImage(str(scans / f"{case}_{ph}.nii.gz"), sitk.sitkFloat32)
    lm = sitk.Resample(sitk.ReadImage(str(lms / f"{case}_{ph}.nii.gz"), sitk.sitkUInt8), img, sitk.Transform(),
                       sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    hu = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(img, 1.0)); lung = sitk.GetArrayFromImage(lm) > 0
    v = ndi.binary_erosion(lung, iterations=3) & (hu > -600)
    v = ndi.binary_opening(v)
    sk = skeletonize(v).astype(bool)
    nb = ndi.convolve(sk.astype(np.uint8), K, mode="constant") - 1
    lab, n = ndi.label(sk & (nb >= 3), K)
    c = np.array(ndi.center_of_mass(np.ones_like(lab), lab, range(1, n + 1))) if n else np.zeros((0, 3))
    sp = np.array(img.GetSpacing())[::-1]; og = np.array(img.GetOrigin())[::-1]
    return c, c * sp + og, sp, og, lung                     # index (z,y,x), mm (z,y,x)


def dvf_at(dvf, idx):
    return np.stack([ndi.map_coordinates(dvf[..., k], idx.T, order=1, mode="nearest") for k in (2, 1, 0)], axis=1)  # -> (dz,dy,dx)


cases = sorted(Path(f).name.replace("_dvf.npy", "") for f in glob.glob(str(ptsdir / "*_dvf.npy")))
data = {}
for c in cases:
    ie, me, sp, og, lung = branch_points(c, "exp"); ii, mi, _, _, _ = branch_points(c, "insp")
    dvf = np.load(ptsdir / f"{c}_dvf.npy").astype(np.float32)
    data[c] = (ie, me, mi, dvf, sp, lung)
rows = []
for n, c in enumerate(cases):
    ie, me, mi, dvf, sp, lung = data[c]
    tree = cKDTree(mi); d = dvf_at(dvf, ie)
    # keep expiration points whose mapped position has inspiration branch points around it (inside the common anatomy)
    un = tree.query(me)[0]; reg = tree.query(me + d)[0]
    other = data[cases[(n + 7) % len(cases)]][3]
    idx2 = ie / (np.array(dvf.shape[:3]) - 1) * (np.array(other.shape[:3]) - 1)
    null = tree.query(me + dvf_at(other, idx2))[0]
    spacing = tree.query(mi, k=2)[0][:, 1]
    g = [np.gradient(dvf[..., k], *sp) for k in (2, 1, 0)]
    J = np.linalg.det(np.stack([np.stack(gi, -1) for gi in g], -2) + np.eye(3))
    rows.append(dict(case=c, n_exp=len(me), n_insp=len(mi), dvf_mm=np.median(np.linalg.norm(d, axis=1)),
                     unreg_med=np.median(un), null_med=np.median(null), reg_med=np.median(reg), reg_p90=np.quantile(reg, .9),
                     reg_within2=np.mean(reg <= 2), null_within2=np.mean(null <= 2), unreg_within2=np.mean(un <= 2),
                     nn_spacing=np.median(spacing), fold_pct=100 * np.mean(J[lung] <= 0)))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv(out, index=False)
print(df.drop(columns="case").median().round(2).to_string())
