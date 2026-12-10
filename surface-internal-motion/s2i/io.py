"""Load CT volumes as (z, y, x) HU arrays in LPS orientation.

After loading: z index increases toward the head, y index increases toward
the back, x index increases toward the patient's left.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import SimpleITK as sitk


@dataclass
class CT:
    hu: np.ndarray          # (z, y, x), float32
    spacing: tuple          # (sz, sy, sx) in mm
    origin_z: float | None  # scanner z of slice 0 in mm, None if unknown


def load_ct(path) -> CT:
    """NIfTI, MetaImage, NRRD file, or a folder holding one DICOM series."""
    p = Path(path)
    if p.is_dir():
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(p)))
        img = reader.Execute()
    else:
        img = sitk.ReadImage(str(p))
    img = sitk.DICOMOrient(img, "LPS")
    hu = sitk.GetArrayFromImage(img).astype(np.float32)
    sx, sy, sz = img.GetSpacing()
    return CT(hu, (sz, sy, sx), float(img.GetOrigin()[2]))


def load_raw(path, shape_xyz, spacing_xyz, offset=-1024.0, dtype="<i2") -> CT:
    """Headerless volume such as the DIR-Lab .img files.

    shape_xyz and spacing_xyz come from the dataset's table. DIR-Lab stores
    slices from the feet upward with row 0 at the front of the patient; check
    one case by eye before a batch run. offset converts stored values to HU.
    """
    nx, ny, nz = shape_xyz
    a = np.fromfile(path, dtype=dtype).reshape(nz, ny, nx).astype(np.float32)
    sx, sy, sz = spacing_xyz
    return CT(a + offset, (sz, sy, sx), None)


def load_mask(path) -> np.ndarray:
    img = sitk.DICOMOrient(sitk.ReadImage(str(path)), "LPS")
    return sitk.GetArrayFromImage(img) > 0
