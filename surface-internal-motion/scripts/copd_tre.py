"""Target registration error on DIR-Lab COPD landmarks for a named field file suffix. Usage: python copd_tre.py suffix [cases...]"""
import sys, numpy as np, os
from scipy import ndimage as ndi
SP = [0.625, 0.645, 0.652, 0.590, 0.647, 0.633, 0.625, 0.586, 0.664, 0.742]; suf = sys.argv[1]; rows = []
for i in ([int(a) for a in sys.argv[2:]] or range(1, 11)):
    c = f"copd_{i:02d}"; f = f"surface-internal-motion/results/dirlab_copd/points/{c}_{suf}.npy"
    if not os.path.exists(f): continue
    sp = (SP[i - 1], SP[i - 1], 2.5); src = f"data/dirlab_copd/copd{i}/copd{i}/copd{i}"
    nz = os.path.getsize(src + "_eBHCT.img") // (512 * 512 * 2)
    lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{src}_300_{tag}_xyz_r1.txt")[:, :3])
    pi, pe = lm("iBH"), lm("eBH"); dvf = np.load(f).astype(np.float32)
    idx = np.stack([pe[:, 2] / 2.0, pe[:, 1] / 1.5, pe[:, 0] / 1.5])
    d = np.stack([ndi.map_coordinates(dvf[..., k], idx, order=1, mode="nearest") for k in range(3)], 1)
    tre = np.linalg.norm(pe + d - pi, axis=1); un = np.linalg.norm(pi - pe, axis=1); rows.append(tre)
    print(f"{c} {suf}: displacement {un.mean():.1f}; TRE mean {tre.mean():.2f} SD {tre.std():.2f} median {np.median(tre):.2f} p95 {np.quantile(tre, .95):.1f} max {tre.max():.1f} >10mm {100 * (tre > 10).mean():.0f}%")
if rows: a = np.concatenate(rows); print(f"all {suf}: n {len(a)} mean {a.mean():.2f} SD {a.std():.2f} median {np.median(a):.2f} p95 {np.quantile(a, .95):.1f}")
