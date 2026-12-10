"""Rigid (translation) alignment of the inspiration scan to the expiration scan over lung and bone, as an image-guidance
analogue. The translation is subtracted from lung and skin displacement, which is the same as aligning first and then
measuring the deformation.

Usage: python scripts/rigid_ref.py scans_dir lungmask_dir points_dir out.csv [max_new]
"""
import sys, os, glob, json, tempfile
from pathlib import Path
import numpy as np, pandas as pd, SimpleITK as sitk, itk
from scipy import ndimage as ndi
scans, lms, pdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 999
done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(columns=["case", "tx", "ty", "tz"])
tmp = tempfile.mkdtemp(); n = 0
for f in sorted(glob.glob(str(pdir / "*_summary.json"))):
    c = json.loads(Path(f).read_text())["case"]
    if c in set(done.case) or n >= limit: continue
    n += 1
    ex = sitk.ReadImage(str(scans / f"{c}_exp.nii.gz"), sitk.sitkFloat32); ih = sitk.ReadImage(str(scans / f"{c}_insp.nii.gz"), sitk.sitkFloat32)
    masks = []
    for im, ph in ((ex, "exp"), (ih, "insp")):
        lm = sitk.Resample(sitk.ReadImage(str(lms / f"{c}_{ph}.nii.gz"), sitk.sitkUInt8), im, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        a = sitk.GetArrayFromImage(im); l = sitk.GetArrayFromImage(lm) > 0
        zz = np.nonzero(l.any(axis=(1, 2)))[0]; yy = np.nonzero(l.any(axis=(0, 2)))[0]; xx = np.nonzero(l.any(axis=(0, 1)))[0]
        box = np.zeros_like(l); box[zz[0]:zz[-1] + 1, max(0, yy[0] - 20):yy[-1] + 40, max(0, xx[0] - 20):xx[-1] + 21] = True
        m = ndi.binary_dilation(l | ((a > 150) & box), iterations=2)          # lungs and thoracic bone
        mi = sitk.GetImageFromArray(m.astype(np.uint8)); mi.CopyInformation(im); masks.append(mi)
    cl = lambda im: sitk.Clamp(im, sitk.sitkFloat32, -1000, 400)
    for nm, im in (("f", cl(ex)), ("m", cl(ih)), ("fm", masks[0]), ("mm", masks[1])): sitk.WriteImage(im, os.path.join(tmp, nm + ".nii.gz"))
    fi, mo = itk.imread(os.path.join(tmp, "f.nii.gz"), itk.F), itk.imread(os.path.join(tmp, "m.nii.gz"), itk.F)
    po = itk.ParameterObject.New(); pm = po.GetDefaultParameterMap("translation", 3)
    pm["MaximumNumberOfIterations"] = ["300"]; pm["ErodeMask"] = ["false"]; pm["AutomaticTransformInitialization"] = ["false"]
    po.AddParameterMap(pm)
    el = itk.ElastixRegistrationMethod.New(fi, mo); el.SetParameterObject(po); el.SetLogToConsole(False); el.SetNumberOfThreads(1)
    el.SetFixedMask(itk.imread(os.path.join(tmp, "fm.nii.gz"), itk.UC)); el.SetMovingMask(itk.imread(os.path.join(tmp, "mm.nii.gz"), itk.UC))
    el.UpdateLargestPossibleRegion()
    t = [float(v) for v in el.GetTransformParameterObject().GetParameterMap(0)["TransformParameters"]]
    done.loc[len(done)] = [c, *t]; done.to_csv(out, index=False); print(c, [round(v, 1) for v in t], flush=True)
print("rigid end", len(done))
