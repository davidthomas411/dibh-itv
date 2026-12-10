"""Spine reference by rigid translation of the vertebral column between the two scans.

Bone-windowed images are matched inside the exhale vertebra region. This replaces
the vertebra-centroid reference, which is noisy when only a few vertebrae are in
the scan. Writes spine_ref.csv and corrected point files (<case>_points_ref.csv).

Usage: python scripts/spine_ref.py scans_dir seg_dir points_dir
"""
import sys, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk

scans, segs, pdir = (Path(a) for a in sys.argv[1:4])
rows = []
for f in sorted(glob.glob(str(pdir / "*_summary.json"))):
    s = json.loads(Path(f).read_text()); case = s["case"]
    exh = sitk.ReadImage(str(scans / f"{case}_exp.nii.gz"), sitk.sitkFloat32)
    inh = sitk.ReadImage(str(scans / f"{case}_insp.nii.gz"), sitk.sitkFloat32)
    m = None
    for v in sorted(glob.glob(str(segs / f"{case}_exp" / "vertebrae_*.nii.gz"))):
        a = sitk.ReadImage(v, sitk.sitkUInt8)
        m = a if m is None else sitk.Or(m, a)
    m = sitk.BinaryDilate(m > 0, [3, 3, 2])
    bone = lambda im: sitk.Clamp(im, sitk.sitkFloat32, 0, 800)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMeanSquares(); R.SetMetricFixedMask(m)
    R.SetMetricSamplingStrategy(R.REGULAR); R.SetMetricSamplingPercentage(0.5, seed=1)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.01, numberOfIterations=200,
                                               relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
    R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([3, 1.5, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
    T = R.Execute(bone(exh), bone(inh))
    tx, ty, tz = T.GetParameters()            # exhale point -> inhale point
    rows.append(dict(case=case, ref_z=tz, ref_y=ty, ref_x=tx, metric=R.GetMetricValue(),
                     old_z=s["spine_shift_z_mm"], old_y=s["spine_shift_y_mm"], old_x=s["spine_shift_x_mm"]))
    p = pd.read_csv(pdir / f"{case}_points.csv")
    p["si_mm"] += tz - s["spine_shift_z_mm"]
    p["ap_mm"] += ty - s["spine_shift_y_mm"]
    p["skin_ap_mm"] += ty - s["spine_shift_y_mm"]
    p["lr_mm"] += s["spine_shift_x_mm"] - tx
    p["d3_mm"] = np.sqrt(p.si_mm ** 2 + p.ap_mm ** 2 + p.lr_mm ** 2)
    p.to_csv(pdir / f"{case}_points_ref.csv", index=False)
d = pd.DataFrame(rows); d.to_csv(pdir.parent / "spine_ref.csv", index=False)
print(d.round(1).to_string(index=False))
