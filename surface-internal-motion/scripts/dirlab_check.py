"""DIR-Lab 4DCT case: (1) target registration error of the pipeline on the 300 expert landmarks (T50 -> T00);
(2) expert-landmark displacement and anterior skin displacement at each phase T00..T50, relative to T50 (end expiration).

Usage: python scripts/dirlab_check.py CasePack_dir case_no nz sx sy sz full_dir dvf.npy out_prefix
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
pack, n, nz = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); sp = np.array(list(map(float, sys.argv[4:7])))
full, dvf_path, outp = Path(sys.argv[7]), sys.argv[8], sys.argv[9]


def lm(path):
    a = np.loadtxt(path)[:, :3]
    return np.stack([(a[:, 0] - 1) * sp[0], (a[:, 1] - 1) * sp[1], (nz - a[:, 2]) * sp[2]], 1)    # mm; z up, slice 0 inferior


e = glob.glob(str(pack / "ExtremePhases" / "*T00_xyz.txt"))[0]
p00, p50 = lm(e), lm(e.replace("T00", "T50"))
dvf = np.load(dvf_path).astype(np.float32)
idx = np.stack([p50[:, 2] / 2.0, p50[:, 1] / 1.5, p50[:, 0] / 1.5])
d = np.stack([ndi.map_coordinates(dvf[..., k], idx, order=1, mode="nearest") for k in range(3)], 1)
un = np.linalg.norm(p00 - p50, axis=1); tre = np.linalg.norm(p50 + d - p00, axis=1)
pd.DataFrame(dict(unreg_mm=un, tre_mm=tre, cc_mm=p50[:, 2] - p00[:, 2])).to_csv(outp + "_tre.csv", index=False)
print(f"landmarks {len(un)}: displacement mean {un.mean():.2f} sd {un.std():.2f} max {un.max():.1f}; "
      f"TRE mean {tre.mean():.2f} sd {tre.std():.2f} median {np.median(tre):.2f} p95 {np.quantile(tre, .95):.2f} max {tre.max():.1f}")
print("TRE by landmark displacement:", {k: round(float(tre[(un >= a) & (un < b)].mean()), 2) for k, (a, b) in
                                         {"<2": (0, 2), "2-5": (2, 5), "5-10": (5, 10), ">=10": (10, 99)}.items() if ((un >= a) & (un < b)).any()})


def skin(t):
    """Anterior skin y (mm, sub-voxel) per (z, x) column."""
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(full / f"dirlab{n}_T{t:02d}.nii.gz")))
    a = ndi.gaussian_filter(a, (0, 1, 1))
    b = a > -500
    lab, k = ndi.label(b); b = lab == (1 + np.argmax(ndi.sum(b, lab, range(1, k + 1))))
    j = np.argmax(b, axis=1); ok = b.any(axis=1) & (j > 0)
    jj = np.clip(j, 1, None); zz, xx = np.indices(j.shape)
    v1, v0 = a[zz, jj, xx], a[zz, jj - 1, xx]
    y = (jj - 1 + np.clip((-500 - v0) / np.where(v1 - v0 == 0, 1, v1 - v0), 0, 1)) * sp[1]
    return np.where(ok, y, np.nan), b


phases = [0, 10, 20, 30, 40, 50]
y50, b50 = skin(50); xmid = np.nonzero(b50)[2].mean() * sp[0]
xs = np.arange(y50.shape[1]) * sp[0]; zs = np.arange(y50.shape[0]) * sp[2]
P = {t: lm(str(pack / "Sampled4D" / f"case{n}_4D-75_T{t:02d}.txt")) for t in phases}
zc = P[50][:, 2]; zlo, zhi = np.quantile(zc, [1 / 3, 2 / 3])
third = np.where(zc < zlo, "lower", np.where(zc < zhi, "middle", "upper"))
rows = []
for t in phases:
    yt, _ = skin(t); dy = y50 - yt                                   # positive anterior
    mid = np.abs(xs - xmid) <= 15; wide = np.abs(xs - xmid) <= 100
    prof = np.nanmean(dy[:, mid], axis=1)
    dd = P[t] - P[50]; d3 = np.linalg.norm(dd, axis=1)
    r = dict(phase=t, surface_region=np.nanmean(dy[:, wide]))
    for k in range(0, len(zs) - 12, 12):
        r[f"mid_z{int(zs[k])}-{int(zs[k + 12])}"] = np.nanmean(prof[k:k + 12])
    for g in ("upper", "middle", "lower"):
        r[f"lm3d_{g}"] = d3[third == g].mean(); r[f"lmcc_{g}"] = -dd[third == g, 2].mean()
    rows.append(r)
df = pd.DataFrame(rows).round(2); df.to_csv(outp + "_4d.csv", index=False)
print(df.T.to_string())
