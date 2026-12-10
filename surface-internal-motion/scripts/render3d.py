"""Shaded 3D renderings of real scan data for the supplement (no synthetic imagery).

Surfaces are found by first-hit ray casting through the segmented volumes and
lit with a simple diffuse and specular model. Outputs PNG files:
  hero.png            inhale scan: skin (translucent), lungs, lung vessels
  vessels_unreg.png   exhale vessels and inhale vessels, unregistered
  vessels_reg.png     exhale vessels and inhale vessels mapped by the registration

Usage: python scripts/render3d.py scans_dir lungmask_dir results_dir case out_dir
"""
import sys
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, body_mask

scans, lms, res, case, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
ISO = 1.0                                   # render voxel size, mm
BG_TOP, BG_BOT = np.array([0.055, 0.07, 0.10]), np.array([0.01, 0.012, 0.018])
LIGHT = np.array([-0.45, -0.75, 0.48]); LIGHT /= np.linalg.norm(LIGHT)      # (x, y, z): from front, upper left
VIEW = np.array([0.0, -1.0, 0.0])
HALF = LIGHT + VIEW; HALF /= np.linalg.norm(HALF)


def load(ph):
    img = sitk.ReadImage(str(scans / f"{case}_{ph}.nii.gz"), sitk.sitkFloat32)
    lm = sitk.Resample(sitk.ReadImage(str(lms / f"{case}_{ph}.nii.gz"), sitk.sitkUInt8), img,
                       sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return img, sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(lm) > 0


def to_iso(vol, spacing_zyx, order=1):
    return ndi.zoom(vol.astype(np.float32), [s / ISO for s in spacing_zyx], order=order)


def vessels(hu, lung):
    v = ndi.binary_erosion(lung, iterations=2) & (hu > -500)
    lab, n = ndi.label(v)
    if n:
        sizes = ndi.sum(v, lab, index=np.arange(1, n + 1))
        v = np.isin(lab, 1 + np.flatnonzero(sizes >= 40))
    return v


def rotate(vol, deg):
    return ndi.rotate(vol, deg, axes=(1, 2), reshape=False, order=1, mode="constant", cval=0.0) if deg else vol


def first_hit(vol, thr=0.5, smooth=1.2):
    """Depth (voxels from the front) of the first voxel above thr along y, per (z, x)."""
    m = vol > thr
    hit = m.any(axis=1)
    d = np.argmax(m, axis=1).astype(np.float32)
    ds = ndi.gaussian_filter(np.where(hit, d, d[hit].mean() if hit.any() else 0), smooth)
    return np.where(hit, ds, np.nan), hit


def shade(depth, hit, base, spec=0.35, shin=24, ambient=0.22):
    d = np.nan_to_num(depth, nan=np.nanmax(depth) if hit.any() else 0)
    gz, gx = np.gradient(d)                         # rows are z (flipped later), columns x
    n = np.stack([gx, -np.ones_like(d), gz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    diff = np.clip(n @ LIGHT, 0, 1)
    sp = np.clip(n @ HALF, 0, 1) ** shin
    facing = np.clip(-(n @ VIEW) * -1, 0, 1)        # 1 when the surface faces the viewer
    col = base[None, None, :] * (ambient + (1 - ambient) * diff)[..., None] + spec * sp[..., None]
    return np.clip(col, 0, 1), np.abs(n[..., 1])


def background(h, w):
    t = np.linspace(0, 1, h)[:, None, None]
    return np.broadcast_to(BG_TOP * (1 - t) + BG_BOT * t, (h, w, 3)).copy()


def save(img, name, scale=2):
    im = Image.fromarray((np.clip(img[::-1], 0, 1) * 255).astype(np.uint8))      # z up
    im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
    im.save(out / name)


# ------------------------------------------------------------------ hero
inh, ih, il = load("insp")
sp = inh.GetSpacing()[::-1]
valid = fov_mask(ih); body = body_mask(ih, valid, sp)
ANGLE = 28
skin_v = rotate(to_iso(body, sp), ANGLE)
lung_v = rotate(to_iso(il, sp), ANGLE)
ves_v = rotate(to_iso(ndi.binary_dilation(vessels(ih, il)), sp), ANGLE)
d_skin, h_skin = first_hit(skin_v, smooth=2.0)
d_lung, h_lung = first_hit(lung_v, smooth=1.5)
d_ves, h_ves = first_hit(ves_v, thr=0.35, smooth=0.6)
img = background(*h_skin.shape)
c_lung, _ = shade(d_lung, h_lung, np.array([0.36, 0.50, 0.66]), spec=0.15)
a = (0.30 * h_lung)[..., None]; img = img * (1 - a) + c_lung * a
c_ves, _ = shade(d_ves, h_ves, np.array([0.95, 0.52, 0.30]), spec=0.45, shin=18)
fog = np.exp(-np.nan_to_num(d_ves - np.nanmin(d_ves)) / 170.0)[..., None]
a = h_ves[..., None] * 1.0; img = img * (1 - a) + (c_ves * (0.35 + 0.65 * fog)) * a
c_skin, ny = shade(d_skin, h_skin, np.array([0.80, 0.86, 0.95]), spec=0.55, shin=40, ambient=0.15)
rim = (1 - ny) ** 1.6
a = (h_skin * np.clip(0.10 + 0.85 * rim, 0, 0.92))[..., None]; img = img * (1 - a) + c_skin * a
save(img, "hero.png")

# ----------------------------------------------- vessel overlays (coronal)
exh, ex, el = load("exp")
esp = exh.GetSpacing()[::-1]
dvf = np.load(res / "points" / f"{case}_dvf.npy").astype(np.float32)
zz, yy, xx = np.meshgrid(*[np.arange(n) for n in ex.shape], indexing="ij")
ox, oy, oz = exh.GetOrigin(); iox, ioy, ioz = inh.GetOrigin(); isx, isy, isz = inh.GetSpacing(); sx, sy, sz = exh.GetSpacing()
vi = ndi.binary_dilation(vessels(ih, il)).astype(np.float32)
ve = to_iso(ndi.binary_dilation(vessels(ex, el)), esp)
d_e, h_e = first_hit(ve, thr=0.35, smooth=0.6)
for name, f in (("vessels_unreg.png", None), ("vessels_reg.png", dvf)):
    px = ox + xx * sx + (f[..., 0] if f is not None else 0)
    py = oy + yy * sy + (f[..., 1] if f is not None else 0)
    pz = oz + zz * sz + (f[..., 2] if f is not None else 0)
    w = ndi.map_coordinates(vi, np.stack([(pz - ioz) / isz, (py - ioy) / isy, (px - iox) / isx]), order=1)
    w = to_iso(w * el, esp)
    d_w, h_w = first_hit(w, thr=0.35, smooth=0.6)
    img = background(*h_e.shape)
    c_e, _ = shade(d_e, h_e, np.array([0.35, 0.62, 0.95]), spec=0.4, shin=18)
    c_w, _ = shade(d_w, h_w, np.array([0.98, 0.55, 0.25]), spec=0.4, shin=18)
    de, dw = np.nan_to_num(d_e, nan=1e6), np.nan_to_num(d_w, nan=1e6)
    both = h_e & h_w & (np.abs(de - dw) <= 2.0)
    front_e = h_e & (de <= dw)
    front_w = h_w & (dw < de)
    img[front_w] = c_w[front_w]; img[front_e] = c_e[front_e]
    c_b, _ = shade(np.minimum(de, dw), both, np.array([0.93, 0.93, 0.93]), spec=0.4, shin=18)
    img[both] = c_b[both]
    save(img, name)
print("rendered", case)
