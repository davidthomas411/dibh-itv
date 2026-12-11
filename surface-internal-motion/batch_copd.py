"""DIR-Lab COPDgene: 10 breath-hold inspiration/expiration pairs with 300 expert landmark pairs each.
Converts, resamples to 1.5 x 1.5 x 2 mm, segments, registers with the same pipeline, and computes target registration error.

Usage: python batch_copd.py [max_new_cases]
"""
import subprocess, os, sys, time, json
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage as ndi
P = "surface-internal-motion"; OUT = f"{P}/results/dirlab_copd/points"; SRC = "data/dirlab_copd"
SP = [0.625, 0.645, 0.652, 0.590, 0.647, 0.633, 0.625, 0.586, 0.664, 0.742]
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 99; done = 0
PART = [int(v) for v in os.environ.get("S2I_PART", "0/1").split("/")]; GPU = ["flock", "/tmp/rider_gpu.lock"]   # S2I_PART=k/n: this copy takes every n-th case; GPU steps take a lock
for d_ in ("data/copd_ds", "data/copd_lm", "seg_copd", OUT): os.makedirs(d_, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
for i in range(1, 11):
    c = f"copd_{i:02d}"; sp = (SP[i - 1], SP[i - 1], 2.5)
    if os.path.exists(f"{OUT}/{c}_tre.csv") or (i - 1) % PART[1] != PART[0]: continue
    if done >= limit: break
    done += 1
    try:
        nz = None
        for ph, tag in (("insp", "iBHCT"), ("exp", "eBHCT")):
            ds = f"data/copd_ds/{c}_{ph}.nii.gz"
            a = np.fromfile(f"{SRC}/copd{i}/copd{i}/copd{i}_{tag}.img", dtype="<i2").reshape(-1, 512, 512); nz = a.shape[0]
            if not os.path.exists(ds):
                a = np.clip(a.astype(np.float32) - 1000.0, -1024, 3000)[::-1].copy()          # slice 0 inferior
                im = sitk.GetImageFromArray(a); im.SetSpacing(sp); t = (1.5, 1.5, 2.0)
                size = [int(round(n * s / q)) for n, s, q in zip(im.GetSize(), sp, t)]
                sitk.WriteImage(sitk.Resample(im, size, sitk.Transform(), sitk.sitkLinear, im.GetOrigin(), t, im.GetDirection(), -1024, sitk.sitkInt16), ds)
            sg = f"seg_copd/{c}_{ph}"
            if not (os.path.isdir(sg) and len(os.listdir(sg)) > 100):
                subprocess.run(GPU + ["timeout", "500", "TotalSegmentator", "-i", ds, "-o", sg, "--fast", "--device", "gpu"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            m = None
            for l in LOBES:
                b = sitk.ReadImage(f"{sg}/{l}.nii.gz"); m = b if m is None else sitk.Or(m, b)
            sitk.WriteImage(m, f"data/copd_lm/{c}_{ph}.nii.gz")
        if not os.path.exists(f"{OUT}/{c}_summary.json"):
            r = subprocess.run([sys.executable, f"{P}/scripts/register_gpu.py", "data/copd_ds", "data/copd_lm", "seg_copd", OUT, c], capture_output=True, text=True)
            if r.returncode: log(c, "registration exit", r.returncode, r.stderr[-300:]); continue
        lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{SRC}/copd{i}/copd{i}/copd{i}_300_{tag}_xyz_r1.txt")[:, :3])
        pi, pe = lm("iBH"), lm("eBH")
        dvf = np.load(f"{OUT}/{c}_dvf_ca3.npy").astype(np.float32)
        idx = np.stack([pe[:, 2] / 2.0, pe[:, 1] / 1.5, pe[:, 0] / 1.5])
        d = np.stack([ndi.map_coordinates(dvf[..., k], idx, order=1, mode="nearest") for k in range(3)], 1)
        un = np.linalg.norm(pi - pe, axis=1); tre = np.linalg.norm(pe + d - pi, axis=1)
        pd.DataFrame(dict(unreg_mm=un, tre_mm=tre, x=pe[:, 0], y=pe[:, 1], z=pe[:, 2])).to_csv(f"{OUT}/{c}_tre.csv", index=False)
        log(c, f"landmark displacement {un.mean():.1f} (SD {un.std():.1f}); TRE mean {tre.mean():.2f} SD {tre.std():.2f} median {np.median(tre):.2f} p95 {np.quantile(tre, .95):.1f} max {tre.max():.1f}")
    except Exception as e:
        log(c, "FAILED", repr(e)[:300])
log("copd batch end")
