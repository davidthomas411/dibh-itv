"""Convert one DIR-Lab 4DCT case pack to NIfTI (HU, slice 0 inferior) and to the 1.5 x 1.5 x 2 mm working grid.

Usage: python scripts/dirlab_prepare.py CasePack_dir case_no nx ny nz sx sy sz out_full out_ds
"""
import sys, glob, re
from pathlib import Path
import numpy as np, SimpleITK as sitk
pack, n = Path(sys.argv[1]), int(sys.argv[2]); nx, ny, nz = map(int, sys.argv[3:6]); sp = tuple(map(float, sys.argv[6:9]))
full, ds = Path(sys.argv[9]), Path(sys.argv[10]); full.mkdir(parents=True, exist_ok=True); ds.mkdir(parents=True, exist_ok=True)
for f in sorted(glob.glob(str(pack / "Images" / "*.img"))):
    t = re.search(r"T(\d\d)", f).group(1)
    a = np.fromfile(f, dtype="<i2").reshape(nz, ny, nx).astype(np.float32) - 1024.0
    a = np.clip(a, -1024, 3000)[::-1].copy()                       # slice 0 inferior
    img = sitk.GetImageFromArray(a); img.SetSpacing(sp)
    sitk.WriteImage(img, str(full / f"dirlab{n}_T{t}.nii.gz"))
    size = [int(round(s * p / q)) for s, p, q in zip(img.GetSize(), sp, (1.5, 1.5, 2.0))]
    r = sitk.Resample(img, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), (1.5, 1.5, 2.0), img.GetDirection(), -1024, sitk.sitkFloat32)
    sitk.WriteImage(r, str(ds / f"dirlab{n}_T{t}.nii.gz"))
print("ok")
