"""Lung-position analysis for one inhale/exhale pair.

Deformable registration (elastix, exhale fixed, inhale moving) gives the
displacement of lung tissue at every exhale position. Points on a 10 mm grid
inside the exhale lung stand in for tumour sites. For each point the script
records spine-referenced displacement, lobe, depth from the lung boundary
and the displacement of the front skin directly anterior to it.

Registration is checked two ways: lobe overlap and distance between lung
vessels of the two scans, before and after registration.

Usage: python scripts/lung_positions.py scans_dir lungmask_dir seg_dir out_dir case_001 [field_name]
"""
import sys, time, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import itk
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, fov_edge, body_mask
from s2i.measures import _first_true
from s2i.organs import load_mask_folder, organ_table, spine_shift

scans_dir, lm_dir, seg_dir, out_dir = (Path(a) for a in sys.argv[1:5])
case = sys.argv[5]
out_dir.mkdir(parents=True, exist_ok=True)
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
         "lung_middle_lobe_right", "lung_lower_lobe_right"]
t0 = time.time()


def read(ph):
    img = sitk.ReadImage(str(scans_dir / f"{case}_{ph}.nii.gz"), sitk.sitkFloat32)
    lm = sitk.ReadImage(str(lm_dir / f"{case}_{ph}.nii.gz"), sitk.sitkUInt8)
    lm = sitk.Resample(lm, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return img, lm


exh, exh_lm = read("exp")
inh, inh_lm = read("insp")
sx, sy, sz = exh.GetSpacing()
ex_hu, in_hu = sitk.GetArrayFromImage(exh), sitk.GetArrayFromImage(inh)
ex_lung, in_lung = sitk.GetArrayFromImage(exh_lm) > 0, sitk.GetArrayFromImage(inh_lm) > 0

# ---- registration -------------------------------------------------------
# With a sixth argument the named field (<case>_<name>.npy in out_dir, made by coarse_gpu.py and refine_convexadam.py) is used
# and no registration is run here. Without it, the original elastix registration below is run.
FIELD = sys.argv[6] if len(sys.argv) > 6 else None
if FIELD:
    dvf = np.load(out_dir / f"{case}_{FIELD}.npy").astype(np.float32); t_reg = float(os.environ.get("S2I_REG_S", 0))
else:
    clamp = lambda im: sitk.Clamp(im, sitk.sitkFloat32, -1000, 100)
    dil = lambda m: sitk.BinaryDilate(m > 0, [4, 4, 3])
    import tempfile, os
    tmp = tempfile.mkdtemp()


    def elastix_field(fix, mov, fmask, mmask, metric, grid_mm, iters, levels):
        """B-spline registration; returns the displacement field on the fixed grid, (z, y, x, [dx, dy, dz]) mm."""
        paths = {}
        for n, im in (("f", fix), ("m", mov), ("fm", fmask), ("mm", mmask)):
            if im is not None:
                paths[n] = os.path.join(tmp, n + ".nii.gz"); sitk.WriteImage(im, paths[n])
        f, m = itk.imread(paths["f"], itk.F), itk.imread(paths["m"], itk.F)
        po = itk.ParameterObject.New()
        bs = po.GetDefaultParameterMap("bspline", levels, grid_mm)
        bs["MaximumNumberOfIterations"] = [str(iters)]
        bs["ErodeMask"] = ["false"]
        if metric:
            bs["Metric"] = [metric, "TransformBendingEnergyPenalty"]
        po.AddParameterMap(bs)
        el = itk.ElastixRegistrationMethod.New(f, m)
        el.SetParameterObject(po); el.SetLogToConsole(False); el.SetNumberOfThreads(1)
        if "fm" in paths: el.SetFixedMask(itk.imread(paths["fm"], itk.UC))
        if "mm" in paths: el.SetMovingMask(itk.imread(paths["mm"], itk.UC))
        el.UpdateLargestPossibleRegion()
        tx = itk.TransformixFilter.New(m)
        tx.SetTransformParameterObject(el.GetTransformParameterObject())
        tx.SetComputeDeformationField(True); tx.SetLogToConsole(False)
        tx.UpdateLargestPossibleRegion()
        return itk.array_from_image(tx.GetOutputDeformationField()).astype(np.float32)


    def sdm(m):
        d = sitk.SignedMaurerDistanceMap(m > 0, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)
        return sitk.Clamp(d, sitk.sitkFloat32, -25, 25)


    # Stage 1: lung shape. Distance maps of the two lung masks, coarse grid.
    # Slices within 12 mm of a cut plane of the exhale lung are ignored.
    core = np.ones(ex_lung.shape, np.uint8); kcut = int(round(12 / sz))
    if ex_lung[0].any(): core[:kcut] = 0
    if ex_lung[-1].any(): core[-kcut:] = 0
    core_img = sitk.GetImageFromArray(core); core_img.CopyInformation(exh)
    d_a = elastix_field(sdm(exh_lm), sdm(inh_lm), core_img, None, "AdvancedMeanSquares", 32.0, 300, 4)
    f_a = sitk.GetImageFromArray(d_a.astype(np.float64), isVector=True); f_a.CopyInformation(exh)
    T_a = sitk.DisplacementFieldTransform(f_a)
    inh_a = sitk.Resample(inh, exh, T_a, sitk.sitkLinear, -1000, sitk.sitkFloat32)
    inl_a = sitk.Resample(inh_lm, exh, T_a, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    # Stage 2: image detail inside the lungs, fine grid.
    if os.environ.get("S2I_REG", "standard") == "sliding":
        # Lung-only registration: tissue outside the lung is set to a constant and the
        # metric is sampled strictly inside the lung masks, so the lung is free to slide
        # along the chest wall.
        def lung_only(img, mask):
            a = np.clip(sitk.GetArrayFromImage(img), -1000, 0); a[sitk.GetArrayFromImage(mask) == 0] = 0
            o = sitk.GetImageFromArray(a.astype(np.float32)); o.CopyInformation(img); return o
        d_b = elastix_field(lung_only(exh, exh_lm), lung_only(inh_a, inl_a), exh_lm > 0, inl_a > 0, None, 10.0, 400, 3)
    else:
        d_b = elastix_field(clamp(exh), clamp(inh_a), dil(exh_lm), dil(inl_a), None, 10.0, 400, 3)
    # Total displacement: d_b(x) + d_a(x + d_b(x))
    _z, _y, _x = np.meshgrid(*[np.arange(n) for n in d_a.shape[:3]], indexing="ij")
    _co = np.stack([_z + d_b[..., 2] / sz, _y + d_b[..., 1] / sy, _x + d_b[..., 0] / sx])
    dvf = np.stack([d_b[..., c] + ndi.map_coordinates(d_a[..., c], _co, order=1, mode="nearest") for c in range(3)], axis=-1)
    del _z, _y, _x, _co
    t_reg = time.time() - t0

# ---- warp inhale labels onto the exhale grid ----------------------------
zz, yy, xx = np.meshgrid(*[np.arange(n) for n in ex_hu.shape], indexing="ij")
ox_e, oy_e, oz_e = exh.GetOrigin(); ox_i, oy_i, oz_i = inh.GetOrigin()
isx, isy, isz = inh.GetSpacing()


def coords(field):
    """Inhale voxel coordinates of every exhale voxel, with or without the field."""
    px = ox_e + xx * sx + (field[..., 0] if field is not None else 0)
    py = oy_e + yy * sy + (field[..., 1] if field is not None else 0)
    pz = oz_e + zz * sz + (field[..., 2] if field is not None else 0)
    return np.stack([(pz - oz_i) / isz, (py - oy_i) / isy, (px - ox_i) / isx])


def warp(vol, field):
    return ndi.map_coordinates(vol, coords(field), order=0, mode="constant", cval=0)


seg_e, seg_i = load_mask_folder(seg_dir / f"{case}_exp"), load_mask_folder(seg_dir / f"{case}_insp")
lab_e = np.zeros(ex_hu.shape, np.uint8); lab_i = np.zeros(in_hu.shape, np.uint8)
for k, n in enumerate(LOBES, 1):
    if n in seg_e: lab_e[seg_e[n]] = k
    if n in seg_i: lab_i[seg_i[n]] = k
dice = {}
for name, f in (("before", None), ("after", dvf)):
    w = warp(lab_i, f)
    for k, n in enumerate(LOBES, 1):
        a, b = lab_e == k, w == k
        if a.sum() > 1000:
            dice[f"dice_{name}_{n[5:]}"] = 2 * (a & b).sum() / (a.sum() + b.sum())


def vessels(hu, lung):
    core = ndi.binary_erosion(lung, iterations=2)
    v = core & (hu > -500)
    return v


v_e, v_i = vessels(ex_hu, ex_lung), vessels(in_hu, in_lung)
core_e = ndi.binary_erosion(ex_lung, iterations=4)
vd = {}
for name, f in (("before", None), ("after", dvf)):
    w = warp(v_i.astype(np.uint8), f) > 0
    d_to_w = ndi.distance_transform_edt(~w, sampling=(sz, sy, sx))
    d_to_e = ndi.distance_transform_edt(~v_e, sampling=(sz, sy, sx))
    sel_e, sel_w = v_e & core_e, w & core_e
    vd[f"vessel_dist_{name}_mm"] = 0.5 * (d_to_w[sel_e].mean() + d_to_e[sel_w].mean())

# ---- spine reference and front skin -------------------------------------
tab_e = organ_table(seg_e, (sz, sy, sx), (oz_e, oy_e, ox_e))
tab_i = organ_table(seg_i, (isz, isy, isx), (oz_i, oy_i, ox_i))
ref, n_vert = spine_shift(tab_i, tab_e)           # inhale minus exhale, (z, y, x)
ref = np.zeros(3) if ref is None else ref


def front_skin(hu, spacing_zyx, origin_y):
    valid = fov_mask(hu); edge = fov_edge(valid)
    body = body_mask(hu, valid, spacing_zyx)
    ant = _first_true(body, 1)
    has = ~np.isnan(ant)
    a, b = np.nonzero(has)
    cut = np.zeros_like(has); cut[a, b] = edge[a, ant[a, b].astype(int), b]
    y = origin_y + ant * spacing_zyx[1]
    y[cut] = np.nan
    return y                                       # (z, x) scanner y of front skin, mm


skin_e = front_skin(ex_hu, (sz, sy, sx), oy_e)
skin_i = front_skin(in_hu, (isz, isy, isx), oy_i)

# ---- sample points ------------------------------------------------------
step = (int(round(10 / sz)), int(round(10 / sy)), int(round(10 / sx)))
inner = ndi.binary_erosion(ex_lung, iterations=1)
depth = ndi.distance_transform_edt(ex_lung, sampling=(sz, sy, sx))
margin = int(round(10 / sz))
rows = []
zr = np.nonzero(ex_lung.any(axis=(1, 2)))[0]
lung_top_cut = bool(ex_lung[-1].any()); lung_bottom_cut = bool(ex_lung[0].any())
for k in range(margin, ex_hu.shape[0] - margin, step[0]):
    for j in range(0, ex_hu.shape[1], step[1]):
        for i in range(0, ex_hu.shape[2], step[2]):
            if not inner[k, j, i] or lab_e[k, j, i] == 0:
                continue
            dx, dy, dz = dvf[k, j, i]
            pz, px = oz_e + k * sz, ox_e + i * sx
            # front skin directly anterior, same scanner column in both scans
            ki = int(round((pz - oz_i) / isz)); ii = int(round((px - ox_i) / isx))
            s_e = skin_e[k, i]
            s_i = skin_i[ki, ii] if 0 <= ki < skin_i.shape[0] and 0 <= ii < skin_i.shape[1] else np.nan
            rows.append(dict(
                case=case, lobe=LOBES[lab_e[k, j, i] - 1][5:],
                z_mm=pz, y_mm=oy_e + j * sy, x_mm=px, depth_mm=depth[k, j, i],
                si_mm=-(dz - ref[0]), ap_mm=-(dy - ref[1]), lr_mm=dx - ref[2],
                skin_ap_mm=-((s_i - s_e) - ref[1]),
                skin_to_point_mm=(oy_e + j * sy) - s_e))
pts = pd.DataFrame(rows)
pts["d3_mm"] = np.sqrt(pts.si_mm ** 2 + pts.ap_mm ** 2 + pts.lr_mm ** 2)
pts.to_csv(out_dir / f"{case}_points.csv", index=False)
summary = dict(case=case, n_points=len(pts), n_vertebrae_ref=n_vert,
               spine_shift_z_mm=float(ref[0]), spine_shift_y_mm=float(ref[1]), spine_shift_x_mm=float(ref[2]),
               lung_top_cut=lung_top_cut, lung_bottom_cut=lung_bottom_cut,
               exhale_lung_ml=float(ex_lung.sum() * sx * sy * sz / 1000),
               inhale_lung_ml=float(in_lung.sum() * isx * isy * isz / 1000),
               register_s=t_reg, total_s=time.time() - t0, **dice, **vd)
Path(out_dir / f"{case}_summary.json").write_text(json.dumps(summary, indent=1, default=float))
if not FIELD: np.save(out_dir / f"{case}_dvf.npy", dvf.astype(np.float16))
print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in summary.items()}, default=float))
print(pts.groupby("lobe")[["si_mm", "ap_mm", "lr_mm", "d3_mm", "skin_ap_mm"]].mean().round(1).to_string())
