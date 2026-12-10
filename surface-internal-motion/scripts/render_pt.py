"""Path-traced rendering of real scan anatomy with Mitsuba 3 (CPU).

Surfaces are extracted from the inhale scan of one pair: skin (threshold body
mask), the five lung lobes (TotalSegmentator) and lung vessels (threshold on
the full-resolution scan), each vessel coloured by its lobe. Nothing in the
image is synthetic anatomy.

Usage: python scripts/render_pt.py hires_scan hires_lungmask ds_scan seg_dir out.png [width] [spp]
"""
import sys, time, tempfile, os
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage import measure
import mitsuba as mi

try:
    mi.set_variant("llvm_ad_rgb")
except Exception:
    mi.set_variant("scalar_rgb")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, body_mask

hires, hires_lm, ds, seg_dir, out_png = sys.argv[1:6]
W = int(sys.argv[6]) if len(sys.argv) > 6 else 480
SPP = int(sys.argv[7]) if len(sys.argv) > 7 else 16
LOBES = {"lung_upper_lobe_right": (0.10, 0.36, 0.85), "lung_middle_lobe_right": (0.05, 0.58, 0.36),
         "lung_lower_lobe_right": (0.90, 0.48, 0.05), "lung_upper_lobe_left": (0.50, 0.28, 0.85),
         "lung_lower_lobe_left": (0.85, 0.20, 0.14)}
tmp = tempfile.mkdtemp(); t0 = time.time()


def mesh(vol, level, spacing_zyx, origin_xyz, name, step=1):
    """Marching cubes on a (z, y, x) volume; returns a Mitsuba ply path in scanner mm (x, y, z)."""
    v, f, _, _ = measure.marching_cubes(vol, level=level, spacing=spacing_zyx, step_size=step)
    xyz = v[:, ::-1] + np.asarray(origin_xyz)[None]
    m = mi.Mesh(name, len(xyz), len(f), has_vertex_normals=False)
    p = mi.traverse(m)
    p["vertex_positions"] = xyz.astype(np.float32).ravel()
    p["faces"] = f[:, ::-1].astype(np.uint32).ravel()
    p.update()
    path = os.path.join(tmp, name + ".ply"); m.write_ply(path)
    return path, len(f)


# ---- low-resolution structures: skin and lobes ---------------------------
dimg = sitk.ReadImage(ds, sitk.sitkFloat32); dhu = sitk.GetArrayFromImage(dimg)
dsp = dimg.GetSpacing()[::-1]; dorg = dimg.GetOrigin()
body = body_mask(dhu, fov_mask(dhu), dsp)
shapes = {}
p, n = mesh(ndi.gaussian_filter(np.pad(body, 2).astype(np.float32), 2.2), 0.5, dsp,
            [dorg[0] - 2 * dsp[2], dorg[1] - 2 * dsp[1], dorg[2] - 2 * dsp[0]], "skin")
shapes["skin"] = dict(type="ply", filename=p, face_normals=False, bsdf=dict(
    type="twosided", material=dict(type="roughplastic", alpha=0.22, diffuse_reflectance=dict(type="rgb", value=[0.78, 0.82, 0.90]))))
lab_ds = np.zeros(dhu.shape, np.uint8)
for k, (name, col) in enumerate(LOBES.items(), 1):
    f = Path(seg_dir) / f"{name}.nii.gz"
    m = sitk.GetArrayFromImage(sitk.ReadImage(str(f))) > 0
    lab_ds[m] = k
    p, n = mesh(ndi.gaussian_filter(m.astype(np.float32), 1.0), 0.5, dsp, dorg, name)
    shapes[name] = dict(type="ply", filename=p, face_normals=False, bsdf=dict(
        type="twosided", material=dict(type="roughplastic", alpha=0.35, diffuse_reflectance=dict(type="rgb", value=list(col)))))

# ---- full-resolution vessels, coloured by lobe ---------------------------
himg = sitk.ReadImage(hires, sitk.sitkFloat32)
iso = 0.75
size = [int(round(n * s / iso)) for n, s in zip(himg.GetSize(), himg.GetSpacing())]
ref = sitk.Image(size, sitk.sitkFloat32); ref.SetSpacing([iso] * 3); ref.SetOrigin(himg.GetOrigin())
hu = sitk.GetArrayFromImage(sitk.Resample(himg, ref, sitk.Transform(), sitk.sitkLinear, -1000))
del himg
lm = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(hires_lm, sitk.sitkUInt8), ref, sitk.Transform(),
                                          sitk.sitkNearestNeighbor, 0)) > 0
lab_img = sitk.GetImageFromArray(lab_ds); lab_img.CopyInformation(dimg)
lab = sitk.GetArrayFromImage(sitk.Resample(lab_img, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
core = ndi.binary_erosion(lm, iterations=3)
soft = ndi.gaussian_filter(hu, 0.8)
ves = core & (soft > -620)
lb, n = ndi.label(ves)
sizes = ndi.sum(ves, lb, index=np.arange(1, n + 1))
ves = np.isin(lb, 1 + np.flatnonzero(sizes >= 150))
del lb
field = np.where(ves, soft, -1000.0).astype(np.float32); field = ndi.gaussian_filter(field, 0.5)
horg = ref.GetOrigin()
for k, (name, col) in enumerate(LOBES.items(), 1):
    sel = ndi.binary_dilation(lab == k, iterations=1)
    vol = np.where(sel, field, -1000.0)
    if (vol > -700).sum() < 500:
        continue
    p, nf = mesh(vol, -700.0, (iso, iso, iso), horg, "ves_" + name)
    bright = [min(1.0, c * 1.05 + 0.04) for c in col]
    shapes["ves_" + name] = dict(type="ply", filename=p, face_normals=False, bsdf=dict(
        type="twosided", material=dict(type="roughplastic", alpha=0.15, diffuse_reflectance=dict(type="rgb", value=bright))))
    print(name, "vessel faces", nf, flush=True)

# ---- camera and lights ---------------------------------------------------
zz, yy, xx = np.nonzero(lab_ds > 0)
c = np.array([dorg[0] + xx.mean() * dsp[2], dorg[1] + yy.mean() * dsp[1], dorg[2] + zz.mean() * dsp[0]])
cam = c + np.array([-330.0, -900.0, 150.0])           # front, slightly from the patient's right and above
T = mi.ScalarTransform4f


def light(pos, size, rgb):
    return dict(type="rectangle", to_world=T().look_at(origin=list(pos), target=list(c), up=[0, 0, 1]) @ T().scale([size, size, 1]),
                emitter=dict(type="area", radiance=dict(type="rgb", value=list(rgb))))


base = dict(
    type="scene",
    sensor=dict(type="perspective", fov=24, to_world=T().look_at(origin=list(cam), target=list(c + [0, 0, -5]), up=[0, 0, 1]),
                film=dict(type="hdrfilm", width=W, height=W, pixel_format="rgba", rfilter=dict(type="gaussian")),
                sampler=dict(type="independent", sample_count=SPP)),
    env=dict(type="constant", radiance=dict(type="rgb", value=[0.16, 0.17, 0.20])),
    key=light(c + [-900, -900, 700], 420, (30, 28, 25)),
    fill=light(c + [1000, -700, -100], 450, (5, 6, 8)),
    rim=light(c + [700, 900, 1100], 450, (22, 25, 30)))
print("scene built %.0f s" % (time.time() - t0), flush=True)


def layer(keys):
    """Returns colour (H, W, 3), alpha from the depth pass, and shading normals."""
    d = dict(base, **{k: shapes[k] for k in keys})
    d["integrator"] = dict(type="aov", aovs="dd:depth,nn:sh_normal", img=dict(type="path", max_depth=6))
    r = np.array(mi.render(mi.load_dict(d)))
    alpha = ndi.gaussian_filter((r[..., 4] > 0).astype(np.float32), 0.6)
    return r[..., :3], alpha[..., None], r[..., 5:8]


def tone(rgb, exposure=1.0):
    x = np.clip(rgb * exposure, 0, None)
    x = x / (1 + x)                                     # soft shoulder
    return np.clip(x, 0, 1) ** (1 / 2.2)


ves, a_ves, _ = layer([k for k in shapes if k.startswith("ves_")])
lob, a_lob, _ = layer([k for k in shapes if k.startswith("lung_")])
skn, a_skn, n_skn = layer(["skin"])
t = np.linspace(0, 1, W)[:, None, None]
img = np.array([0.060, 0.072, 0.100]) * (1 - t) + np.array([0.010, 0.012, 0.018]) * t
img = np.broadcast_to(img, (W, W, 3)).copy()
# order from the back: vessels, lobes (translucent), skin (more opaque where it turns away from the viewer)
img = img * (1 - a_ves) + tone(ves, 0.70) * a_ves
a = a_lob * 0.42; img = img * (1 - a) + tone(lob, 0.65) * a
view = (c - cam) / np.linalg.norm(c - cam)
facing = np.abs(n_skn @ view)[..., None]
a = a_skn * np.clip(0.09 + 0.85 * (1 - facing) ** 1.6, 0, 0.92)
img = img * (1 - a) + tone(skn, 0.5) * a
from PIL import Image
Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(out_png)
print("rendered %s %dx%d spp %d in %.0f s (%s)" % (out_png, W, W, SPP, time.time() - t0, mi.variant()))
