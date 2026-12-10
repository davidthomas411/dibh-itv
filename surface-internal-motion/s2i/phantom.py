"""Synthetic chest phantom with known surface and organ motion.

Used only to test that the measurement code returns the values built into
the phantom. It says nothing about real anatomy.
"""
import numpy as np

VOX = (2.5, 1.5, 1.5)            # (z, y, x) mm
SIZE_MM = (330.0, 390.0, 480.0)  # (z, y, x)
X0, YC = 240.0, 215.0            # body centre line, mm
B_POST, A_LAT = 110.0, 170.0     # posterior and lateral semi-axes, mm
Z_TOP, Z_SHOULDER = 300.0, 215.0 # lung apex and start of taper, mm
Z_DOME = 125.0                   # exhale lung base at the dome centre, mm
DOME_R = 150.0
LUNG_DX, LUNG_RX = 78.0, 55.0
VERT = [(f"vertebrae_T{12 - i}", 30.0 + 28.0 * i) for i in range(10)]  # name, centre z

# Rigid organs: centre (x, y, z) on exhale relative to (X0, YC, Z_DOME),
# half-sizes, fraction of diaphragm descent followed (si), fraction of chest
# rise followed (ap), and SD of motion unrelated to either (mm).
ORGANS = {
    "heart":     dict(c=(25, -28, 45),  r=(42, 38, 40), si=0.50, ap=0.30, sd=2.0),
    "esophagus": dict(c=(8, 22, 60),    r=(8, 8, 45),   si=0.15, ap=0.05, sd=1.5),
    "aorta":     dict(c=(22, 40, 55),   r=(12, 12, 50), si=0.05, ap=0.00, sd=1.0),
    "trachea":   dict(c=(0, -5, 150),   r=(9, 9, 22),   si=0.25, ap=0.10, sd=1.5),
    "liver":     dict(c=(-70, 0, -48),  r=(70, 60, 28), si=1.00, ap=0.20, sd=1.5),
}
LABELS = {n: i + 1 for i, n in enumerate(
    ["lung_right", "lung_left"] + list(ORGANS) + [v for v, _ in VERT])}


def draw_subject(rng):
    """Random motion amplitudes for one synthetic subject."""
    chest = rng.uniform(4, 20)       # front chest rise at midline, mm
    abdo = rng.uniform(2, 25)        # front abdominal rise at midline, mm
    d_r = float(np.clip(2.0 * abdo + 0.8 * chest + rng.normal(0, 4), 10, 70))
    d_l = float(np.clip(d_r + rng.normal(0, 3), 10, 70))
    b_ant = rng.uniform(100, 130)
    organs = {}
    for n, o in ORGANS.items():
        d = d_l if n in ("heart",) else d_r if n == "liver" else 0.5 * (d_r + d_l)
        organs[n] = dict(si=o["si"] * d + rng.normal(0, o["sd"]),
                         ap=o["ap"] * chest + rng.normal(0, o["sd"]),
                         lr=rng.normal(0, 0.5 * o["sd"]))
    return dict(chest=chest, abdo=abdo, d_right=d_r, d_left=d_l, b_ant=b_ant, organs=organs)


def rise(z, p, inhale):
    """Front surface rise at height z (mm) for the inhale state."""
    if not inhale:
        return np.zeros_like(z, dtype=float)
    w = 1.0 / (1.0 + np.exp(-(z - Z_DOME) / 15.0))
    return p["abdo"] + (p["chest"] - p["abdo"]) * w


def build(p, inhale, rng, noise_hu=20.0):
    """Return (hu, labels) on the full grid, arrays indexed (z, y, x)."""
    nz, ny, nx = (int(round(s / v)) for s, v in zip(SIZE_MM, VOX))
    z = (np.arange(nz) * VOX[0])[:, None, None]
    y = (np.arange(ny) * VOX[1])[None, :, None]
    x = (np.arange(nx) * VOX[2])[None, None, :]
    b_ant = p["b_ant"] + rise(z, p, inhale)
    b = np.where(y < YC, b_ant, B_POST)
    body = ((x - X0) / A_LAT) ** 2 + ((y - YC) / b) ** 2 <= 1.0
    hu = np.full((nz, ny, nx), -1000.0, np.float32)
    hu[body] = 40.0
    couch = (y >= YC + B_POST) & (y <= YC + B_POST + 15) & (np.abs(x - X0) <= 210)
    hu[np.broadcast_to(couch, hu.shape)] = 100.0
    lab = np.zeros((nz, ny, nx), np.uint8)

    for name, zc in VERT:
        m = ((x - X0) ** 2 + (y - (YC + 62)) ** 2 <= 18.0 ** 2) & (np.abs(z - zc) <= 12.0)
        hu[m] = 400.0
        lab[m] = LABELS[name]

    lung_ap = 0.62 * (p["b_ant"] + (p["chest"] if inhale else 0.0))
    for side, sgn, d in (("right", -1, p["d_right"]), ("left", 1, p["d_left"])):
        xc, yl = X0 + sgn * LUNG_DX, YC - 12.0
        taper = np.clip((z - Z_SHOULDER) / (Z_TOP - Z_SHOULDER), 0, 1)
        r2 = ((x - xc) / LUNG_RX) ** 2 + ((y - yl) / lung_ap) ** 2
        dome = Z_DOME - (d if inhale else 0.0) - ((x - xc) ** 2 + (y - yl) ** 2) / (2 * DOME_R)
        m = (r2 <= 1.0 - taper ** 2) & (z > dome) & (z <= Z_TOP)
        hu[m] = -880.0 if inhale else -820.0
        lab[m] = LABELS[f"lung_{side}"]

    for name, o in ORGANS.items():
        mv = p["organs"][name]
        cx = X0 + o["c"][0] + (mv["lr"] if inhale else 0.0)
        cy = YC + o["c"][1] - (mv["ap"] if inhale else 0.0)
        cz = Z_DOME + o["c"][2] - (mv["si"] if inhale else 0.0)
        rx, ry, rz = o["r"]
        m = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2 <= 1.0
        hu[m] = -900.0 if name == "trachea" else 50.0
        lab[m] = LABELS[name]

    hu += rng.normal(0, noise_hu, hu.shape).astype(np.float32)
    return hu, lab


def acquire(hu, lab, mode, rng):
    """Apply a scan protocol. Returns hu, lab and the crop offsets used.

    full       whole grid
    lung_only  slices from 10 mm below the lowest lung voxel to 10 mm above
               the apex (each breath-hold scan positioned on its own lungs)
    small_fov  lung_only plus a 340 mm circular reconstruction, padded -2000
    """
    y_shift = 0
    if mode != "full":
        zz = np.nonzero((lab == LABELS["lung_right"]) | (lab == LABELS["lung_left"]))[0]
        lo = max(0, zz.min() - int(10 / VOX[0]))
        hi = min(hu.shape[0], zz.max() + int(10 / VOX[0]) + 1)
        hu, lab = hu[lo:hi], lab[lo:hi]
        y_shift = int(rng.integers(-6, 7))           # couch height differs between scans
        hu = np.roll(hu, y_shift, axis=1)
        lab = np.roll(lab, y_shift, axis=1)
    if mode == "small_fov":
        n = 2 * int(round(170.0 / VOX[1]))
        cy, cx = int(round(YC / VOX[1])) + y_shift - int(20 / VOX[1]), int(round(X0 / VOX[2]))
        hu = hu[:, cy - n // 2: cy + n // 2, cx - n // 2: cx + n // 2].copy()
        lab = lab[:, cy - n // 2: cy + n // 2, cx - n // 2: cx + n // 2].copy()
        yy, xx = np.ogrid[:n, :n]
        outside = (yy - (n - 1) / 2) ** 2 + (xx - (n - 1) / 2) ** 2 > (n / 2) ** 2
        hu[:, outside] = -2000.0
        lab[:, outside] = 0
    return hu, lab


def masks_from_labels(lab):
    return {n: lab == i for n, i in LABELS.items() if (lab == i).any()}
