"""Two-page supporting document (PDF, letter, 0.5 in margins, 11 pt sans), measured data only.

Usage: python scripts/supporting_doc.py scans_dir lungmask_dir seg_dir results_dir case out.pdf
"""
import sys, json, glob, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2i.masks import fov_mask, fov_edge, body_mask
from s2i.measures import _first_true
from s2i.organs import load_mask_folder

scans, lms, segs, res = (Path(a) for a in sys.argv[1:5])
case, out_pdf = sys.argv[5], sys.argv[6]
BLUE, ORANGE, GREEN, PURPLE, RED, MUTED, RULE = "#1F4E79", "#C0561F", "#2E7D5B", "#6B4C9A", "#B3261E", "#5C5C5C", "#C9C9C9"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "pdf.fonttype": 42})
HALO = [pe.withStroke(linewidth=2.5, foreground="black")]
PW, PH, M = 8.5, 11.0, 0.5                       # page and margin, inches
FS = 11                                          # body and caption size


def box(x, y, w, h):
    """Axes rectangle from inches measured from the top-left margin corner."""
    return [(M + x) / PW, 1 - (M + y + h) / PH, w / PW, h / PH]


CAPS = []; CROPS = {}


def text(fig, y, s, width=104, bold_prefix=None):
    """Wrapped 11 pt paragraph starting y inches below the top margin; returns the y below it."""
    CAPS.append(" ".join(s.split()))
    lines = textwrap.wrap(" ".join(s.split()), width)
    fig.text(M / PW, 1 - (M + y) / PH, "\n".join(lines), fontsize=FS, va="top", linespacing=1.25)
    if bold_prefix:
        fig.text(M / PW, 1 - (M + y) / PH, bold_prefix, fontsize=FS, va="top", weight="bold")
    return y + len(lines) * FS * 1.25 / 72 + 0.08


def letter(ax, s, color="white"):
    ax.text(0.03, 0.96, s, transform=ax.transAxes, fontsize=12, weight="bold", va="top", color=color, zorder=10,
            bbox=dict(facecolor="black", edgecolor="none", pad=1.5) if color == "white" else None)


def load(ph):
    img = sitk.ReadImage(str(scans / f"{case}_{ph}.nii.gz"), sitk.sitkFloat32)
    lm = sitk.Resample(sitk.ReadImage(str(lms / f"{case}_{ph}.nii.gz"), sitk.sitkUInt8), img,
                       sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    hu = sitk.GetArrayFromImage(img)
    body = body_mask(hu, fov_mask(hu), img.GetSpacing()[::-1])
    return img, hu, sitk.GetArrayFromImage(lm) > 0, body


exh, ex, ex_l, ex_b = load("exp"); inh, ih, in_l, in_b = load("insp")
sx, sy, sz = exh.GetSpacing(); ox, oy, oz = exh.GetOrigin()
isx, isy, isz = inh.GetSpacing(); iox, ioy, ioz = inh.GetOrigin()
dvf = np.load(res / "points" / f"{case}_dvf.npy").astype(np.float32)
seg_i = load_mask_folder(segs / f"{case}_insp")
pts_all = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(res / "points" / "*_points_abs.csv")))], ignore_index=True)
qc = pd.read_csv(res / "registration_qc.csv")
sp = pd.read_csv(res / "surrogate_by_pair.csv")
one = sp.drop_duplicates("case")
GROUPS = ["upper lobes", "middle lobe", "lower lobes"]
GCOL = dict(zip(GROUPS, (BLUE, GREEN, ORANGE)))
LOBE_COL = {"lung_upper_lobe_right": BLUE, "lung_middle_lobe_right": GREEN, "lung_lower_lobe_right": ORANGE,
            "lung_upper_lobe_left": PURPLE, "lung_lower_lobe_left": RED}
xmid = ox + np.nonzero(ex_b)[2].mean() * sx       # body midline, scanner mm
zm = oz + 25.0                                   # level of the tracked point: 25 mm above the lowest exhale slice
med_iqr = lambda s, d=0: f"{s.median():.{d}f} ({s.quantile(.25):.{d}f} to {s.quantile(.75):.{d}f})"

with PdfPages(out_pdf) as pdf:
    # ================================================================ page 1
    fig = plt.figure(figsize=(PW, PH))
    fig.text(M / PW, 1 - M / PH, "Innovation/Impact", fontsize=FS, va="top", weight="bold")
    y = text(fig, 0.2, "Innovation. Published measurements of external-to-internal correspondence come mainly from fluoroscopy or 4DCT "
             "during tidal breathing and report the tumor of each patient. This work maps the correspondence across the whole lung "
             "at breath-hold amplitude, at 61,002 possible tumor locations in 30 public paired breath-hold CT scans, with an automated pipeline "
             "and for both a marker-block and a surface surrogate. Impact. The map gives the lung displacement expected inside a 3 mm "
             "or 5 mm surrogate window by lobe, which informs window selection and margins for breath-hold lung SBRT. The method runs "
             "unattended on public data and can be repeated on larger cohorts.")

    # ---- Figure 1: three equal panels on the inhale scan
    S = 1.9; gap = 0.12; y0 = y + 0.05
    span = max(ih.shape[2] * isx, ih.shape[1] * isy, ih.shape[0] * isz)
    pts = pd.read_csv(res / "points" / f"{case}_points_abs.csv")
    low = pts[pts.lobe == "lower_lobe_right"]; mm_ = low[["si_mm", "ap_mm", "lr_mm"]].mean()
    score = (low.si_mm - mm_.si_mm) ** 2 + (low.ap_mm - mm_.ap_mm) ** 2 + 4 * low.lr_mm ** 2 + 0.02 * (low.depth_mm - 25) ** 2
    pt = low.loc[score.idxmin()]
    kzi = int(round((zm - ioz) / isz)); kze = int(round((zm - oz) / sz))
    cx = iox + ih.shape[2] * isx / 2; cy = ioy + ih.shape[1] * isy / 2; cz = ioz + ih.shape[0] * isz / 2

    # A: axial at the tracked level, both skin contours, tracked point and surface region
    X1 = (7.5 - 3 * S - 2 * gap - 0.55) / 2
    ax = fig.add_axes(box(X1, y0, S, S)); ax.set_facecolor("black")
    ax.imshow(ih[kzi], cmap="gray", vmin=-1000, vmax=300, extent=[iox, iox + ih.shape[2] * isx, ioy + ih.shape[1] * isy, ioy])
    ax.contour(ox + np.arange(ex.shape[2]) * sx, oy + np.arange(ex.shape[1]) * sy, ex_b[kze], [0.5], colors="#4FA3FF", linewidths=1.8)
    ax.contour(iox + np.arange(ih.shape[2]) * isx, ioy + np.arange(ih.shape[1]) * isy, in_b[kzi], [0.5], colors="#FF9A3C", linewidths=1.8)
    front = ioy + np.argmax(in_b[kzi], axis=0) * isy; xs = iox + np.arange(ih.shape[2]) * isx; has = in_b[kzi].any(axis=0)
    sel = has & (np.abs(xs - xmid) <= 15); ax.plot(xs[sel], front[sel] - 14, color="white", lw=3.0)
    ax.set_xlim(cx - span / 2, cx + span / 2); ax.set_ylim(cy + span / 2, cy - span / 2); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); [sp_.set_visible(False) for sp_ in ax.spines.values()]; letter(ax, "A")

    # B: coronal, lobe outlines and lung displacement vectors
    jl = int(np.nonzero(in_l)[1].mean()); yl = ioy + jl * isy; je = int(round((yl - oy) / sy))
    ax = fig.add_axes(box(X1 + S + gap, y0, S, S)); ax.set_facecolor('black')
    ax.imshow(ih[::-1, jl, :], cmap="gray", vmin=-1000, vmax=300,
              extent=[iox, iox + ih.shape[2] * isx, ioz, ioz + ih.shape[0] * isz])
    for name, col in LOBE_COL.items():
        if name in seg_i and seg_i[name][:, jl, :].any():
            ax.contour(iox + np.arange(ih.shape[2]) * isx, ioz + np.arange(ih.shape[0]) * isz, seg_i[name][:, jl, :], [0.5],
                       colors=col, linewidths=1.9)
    st = (max(1, int(round(16 / sz))), max(1, int(round(16 / sx))))
    zs, xs2 = np.mgrid[st[0] // 2:ex.shape[0]:st[0], st[1] // 2:ex.shape[2]:st[1]]
    m = ndi.binary_erosion(ex_l[:, je, :], iterations=2)[zs, xs2]
    mag = np.linalg.norm(dvf, axis=-1); NORM = matplotlib.colors.Normalize(0, float(np.ceil(np.quantile(mag[ex_l], 0.99) / 10) * 10)); CM = "plasma"
    ax.quiver(ox + xs2[m] * sx, oz + zs[m] * sz, dvf[zs, je, xs2, 0][m], dvf[zs, je, xs2, 2][m], mag[zs, je, xs2][m], cmap=CM, norm=NORM,
              angles="xy", scale_units="xy", scale=1, width=0.009, headwidth=3.5, edgecolor="black", linewidth=0.3)
    ax.set_xlim(cx - span / 2, cx + span / 2); ax.set_ylim(cz - span / 2, cz + span / 2); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); [sp_.set_visible(False) for sp_ in ax.spines.values()]; letter(ax, "B")

    # C: sagittal through the right lower lobe, skin at both states, tracked point and one lung point
    ix = int(round((pt.x_mm - iox) / isx)); ixe = int(round((pt.x_mm - ox) / sx))
    ax = fig.add_axes(box(X1 + 2 * (S + gap), y0, S, S)); ax.set_facecolor('black')
    ax.imshow(ih[::-1, :, ix], cmap="gray", vmin=-1000, vmax=300,
              extent=[ioy, ioy + ih.shape[1] * isy, ioz, ioz + ih.shape[0] * isz])
    ze = oz + np.arange(ex.shape[0]) * sz
    se = oy + np.argmax(ex_b[:, :, ixe], axis=1) * sy
    si_ = ioy + np.argmax(in_b[:, :, ix], axis=1) * isy; zi = ioz + np.arange(ih.shape[0]) * isz
    ax.plot(se, ze, color="#4FA3FF", lw=1.8); ax.plot(si_[(zi >= ze[0]) & (zi <= ze[-1])], zi[(zi >= ze[0]) & (zi <= ze[-1])], color="#FF9A3C", lw=1.8)
    y_e = se[kze]; y_i = si_[kzi]
    sty = (max(1, int(round(16 / sz))), max(1, int(round(16 / sy))))
    zs3, ys3 = np.mgrid[sty[0] // 2:ex.shape[0]:sty[0], sty[1] // 2:ex.shape[1]:sty[1]]
    m3 = ndi.binary_erosion(ex_l[:, :, ixe], iterations=2)[zs3, ys3]
    qv = ax.quiver(oy + ys3[m3] * sy, oz + zs3[m3] * sz, dvf[zs3, ys3, ixe, 1][m3], dvf[zs3, ys3, ixe, 2][m3], mag[zs3, ys3, ixe][m3], cmap=CM, norm=NORM,
                   angles="xy", scale_units="xy", scale=1, width=0.009, headwidth=3.5, edgecolor="black", linewidth=0.3)
    ax.plot([y_e - 9, y_e - 9], [zm - 15, zm + 15], color="white", lw=3.0)
    ax.set_xlim(cy - span / 2, cy + span / 2); ax.set_ylim(cz - span / 2, cz + span / 2); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal"); [sp_.set_visible(False) for sp_ in ax.spines.values()]; letter(ax, "C")
    cax = fig.add_axes(box(X1 + 3 * S + 2 * gap + 0.08, y0 + 0.15, 0.09, S - 0.3)); cb = fig.colorbar(qv, cax=cax)
    cb.set_label("Lung displacement (mm)", fontsize=8); cb.ax.tick_params(labelsize=7.5)
    CROPS["fig1"] = (0, y0, y0 + S)
    y = text(fig, y0 + S + 0.08, "Figure 1. Measurement in one patient, shown on the full-inspiration CT. Blue lines are the skin at end expiration and "
             "orange lines are the skin at full inspiration. The white bar marks the 30 mm skin patch used as the marker-block surrogate, "
             f"which moved {abs(y_e - y_i):.0f} mm anteriorly in this patient. Arrows show lung displacement from end expiration to full "
             "inspiration, drawn to scale and colored by three-dimensional magnitude. (A) Axial slice at the level of the surrogate. "
             "(B) Coronal slice with lobe outlines. (C) Sagittal slice through the right lung.")

    # ---- Table 1
    S_ = pd.DataFrame([json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(res / "points" / "*_summary.json")))])
    rows = [["Paired breath-hold CT scans (public Learn2Reg lung set)", f"{len(S_)}"],
            ["Lung volume at full inspiration, L, median (range)", f"{S_.inhale_lung_ml.median() / 1000:.1f} ({S_.inhale_lung_ml.min() / 1000:.1f} to {S_.inhale_lung_ml.max() / 1000:.1f})"],
            ["Marker-block surrogate AP displacement, mm", med_iqr(one.marker, 1)],
            ["Surface-region surrogate AP displacement, mm", med_iqr(one.surface.dropna(), 1)]]
    for g in GROUPS:
        q = sp[sp.group == g]
        rows.append([f"{g.capitalize()}: CC / AP / 3D displacement, mm", f"{med_iqr(q.cc)} / {med_iqr(q.ap)} / {med_iqr(q.d3)}"])
    y += 0.02
    y = text(fig, y, "Table 1. Cohort and displacement measured between end expiration and full inspiration. "
             "Median (interquartile range) unless stated.") - 0.2
    ax = fig.add_axes(box(0, y + 0.2, 7.5, 1.75)); ax.axis("off")
    tb = ax.table(cellText=rows, cellLoc="left", loc="upper left", colWidths=[0.52, 0.48])
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.05)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#C9C9C9"); cell.visible_edges = "B"
    y += 0.2 + 1.38

    # ---- Figure 2: registration accuracy (surface renderings of the segmented scan data, and residual error against displacement)
    import vtk
    from vtk.util import numpy_support as vnp

    def surface(vol, color, opacity, sigma=0.8):
        v = ndi.gaussian_filter(vol.astype(np.float32), sigma)
        im = vtk.vtkImageData(); im.SetDimensions(v.shape[2], v.shape[1], v.shape[0]); im.SetSpacing(sx, sy, sz)
        im.GetPointData().SetScalars(vnp.numpy_to_vtk(v.ravel(), deep=True))
        fe = vtk.vtkFlyingEdges3D(); fe.SetInputData(im); fe.SetValue(0, 0.5)
        sm = vtk.vtkWindowedSincPolyDataFilter(); sm.SetInputConnection(fe.GetOutputPort()); sm.SetNumberOfIterations(15)
        nm = vtk.vtkPolyDataNormals(); nm.SetInputConnection(sm.GetOutputPort()); nm.SetFeatureAngle(80)
        mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(nm.GetOutputPort()); mp.ScalarVisibilityOff()
        ac = vtk.vtkActor(); ac.SetMapper(mp); pr = ac.GetProperty()
        pr.SetColor(*matplotlib.colors.to_rgb(color)); pr.SetOpacity(opacity); pr.SetSpecular(0.15); pr.SetAmbient(0.25); pr.SetDiffuse(0.8)
        return ac

    def render(actors, w_px, h_px):
        rn = vtk.vtkRenderer(); rn.SetBackground(1, 1, 1); rn.SetUseDepthPeeling(1); rn.SetMaximumNumberOfPeels(30); rn.SetOcclusionRatio(0.0)
        for ac in actors: rn.AddActor(ac)
        win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.SetAlphaBitPlanes(1); win.SetMultiSamples(0); win.AddRenderer(rn); win.SetSize(w_px, h_px)
        X, Y, Z = ex.shape[2] * sx, ex.shape[1] * sy, ex.shape[0] * sz
        cam = rn.GetActiveCamera(); cam.ParallelProjectionOn(); cam.SetFocalPoint(X / 2, Y / 2, Z / 2)
        cam.SetPosition(X / 2 - 0.25 * 1500, Y / 2 - 1500, Z / 2 + 0.22 * 1500); cam.SetViewUp(0, 0, 1)
        rn.ResetCamera(); cam.SetParallelScale(cam.GetParallelScale() * 0.50); rn.ResetCameraClippingRange(); win.Render()
        f = vtk.vtkWindowToImageFilter(); f.SetInput(win); f.Update(); o = f.GetOutput(); d = o.GetDimensions()
        return vnp.vtk_to_numpy(o.GetPointData().GetScalars()).reshape(d[1], d[0], -1)[::-1, :, :3]

    def vessels(hu, lung):
        return ndi.binary_erosion(lung, iterations=2) & (hu > -500)

    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in ex.shape], indexing="ij")

    def warp(vol, f):
        px = ox + xx * sx + (f[..., 0] if f is not None else 0)
        py = oy + yy * sy + (f[..., 1] if f is not None else 0)
        pz = oz + zz * sz + (f[..., 2] if f is not None else 0)
        return ndi.map_coordinates(vol, np.stack([(pz - ioz) / isz, (py - ioy) / isy, (px - iox) / isx]), order=0)

    ve, vi = vessels(ex, ex_l), vessels(ih, in_l).astype(np.uint8)
    vi_un, vi_reg = warp(vi, None) > 0, warp(vi, dvf) > 0
    w2, h2 = 3.7, 1.75
    for n, (vmov, lab_) in enumerate(((vi_un, "A"), (vi_reg, "B"))):
        img_ = render([surface(ve, BLUE, 1.0, 0.5), surface(vmov, ORANGE, 1.0, 0.5), surface(ex_l, "#8A8A8A", 0.16, 1.2),
                       surface(ex_b, "#9A9A9A", 0.10, 1.5)], int(w2 * 300), int(h2 * 300))
        ax = fig.add_axes(box(n * (w2 + 0.08), y, w2, h2)); ax.imshow(img_); ax.axis("off"); letter(ax, lab_, color="#111111")
    disp = np.linalg.norm(dvf, axis=-1)[ve]
    resid = ndi.distance_transform_edt(~vi_reg, sampling=(sz, sy, sx))[ve]
    CROPS["fig2"] = (0, y - 0.02, y + h2 + 0.04)
    va_ = qc.vessel_dist_after_mm
    text(fig, y + h2 + 0.08, "Figure 2. Registration in the Figure 1 patient. Surface renderings of the body (transparent), the lungs and the "
         "pulmonary vessels on the end-expiration scan. Vessels at end expiration are blue and vessels at full inspiration are "
         "orange. (A) No registration. (B) After deformable registration, with the full-inspiration vessels mapped onto the "
         f"end-expiration scan. In this patient the median displacement of vessel voxels was {np.median(disp):.0f} mm and the median "
         f"distance to the nearest mapped vessel after registration was {np.median(resid):.1f} mm. Over all 30 patients the mean "
         f"distance between the vessel surfaces after registration was {va_.median():.1f} mm (interquartile range {va_.quantile(.25):.1f} to {va_.quantile(.75):.1f} mm).")
    pdf.savefig(fig); plt.close(fig)

    # ================================================================ page 2
    fig = plt.figure(figsize=(PW, PH))
    # ---- Figure 3: lobe displacement against the tracked-point surrogate
    w3, h3, gx, gy = 1.95, 1.42, 0.85, 0.26
    k = 0; R3 = {}
    XL3 = float(np.ceil(np.nanmax(sp[['marker', 'surface']].values) / 5) * 5)
    YL3 = (float(np.floor(sp[['ap', 'cc']].values.min() / 10) * 10), float(np.ceil(sp[['ap', 'cc']].values.max() / 10) * 10))
    for i, (comp, cname) in enumerate((("ap", "AP"), ("cc", "CC"))):
        for j, g in enumerate(GROUPS):
            q = sp[sp.group == g]
            ax = fig.add_axes(box(0.55 + j * (w3 + gx - 0.3), i * (h3 + gy), w3, h3))
            qs = q.dropna(subset=["surface"]); qm = q.dropna(subset=["marker"])
            ax.scatter(qm.marker, qm[comp], s=12, color=GCOL[g], linewidths=0, label="marker block")
            ax.scatter(qs.surface, qs[comp], s=12, marker="s", facecolors="none", edgecolors=GCOL[g], linewidths=0.8, label="surface region")
            ax.axhline(0, color=RULE, lw=0.6)
            R3[(g, comp)] = (np.corrcoef(qm.marker, qm[comp])[0, 1], np.corrcoef(qs.surface, qs[comp])[0, 1])
            ax.set_ylabel(f"{g.capitalize().replace(' lobes', '-lobe').replace(' lobe', '-lobe')} {cname} (mm)", fontsize=8.5)
            if i == 1: ax.set_xlabel("Surrogate AP displacement (mm)", fontsize=8.5)
            if k == 0: ax.legend(loc="lower right", fontsize=7.5, frameon=False, handletextpad=0.1, borderaxespad=0.1)
            ax.tick_params(labelsize=8); ax.set_xlim(0, XL3); ax.set_ylim(*YL3)
            letter(ax, "ABCDEF"[k], color="#111111"); k += 1
    rr = lambda comp, n: ", ".join(f"{R3[(g, comp)][n]:.2f}" for g in GROUPS)
    CROPS["fig3"] = (1, -0.03, 2 * (h3 + gy) + 0.10)
    y = text(fig, 2 * (h3 + gy) + 0.12, "Figure 3. Lobe displacement against surrogate anteroposterior (AP) displacement between end "
             "expiration and full inspiration. Each patient contributes one filled circle for the marker-block surrogate "
             "and one open square for the surface-region surrogate. (A-C) AP lobe "
             "displacement, positive anterior. (D-F) Craniocaudal (CC) lobe displacement, positive caudal. Vertical axes show the "
             "mean displacement of the lobe group. For AP lobe displacement the correlation coefficients for the upper, middle and "
             f"lower lobes were {rr('ap', 0)} with the marker block and {rr('ap', 1)} with the surface region. For CC lobe "
             f"displacement they were {rr('cc', 0)} and {rr('cc', 1)}.")

    # ---- Figure 4: ratio, and measured data with the 3 mm and 5 mm windows
    y += 0.1; h4 = 1.9; w4 = 1.62; rng = np.random.default_rng(1)
    ax = fig.add_axes(box(0.5, y, 1.75, h4))
    XM = float(np.ceil(one.marker.max() / 5) * 5 + 9); YM = float(np.ceil(sp.d3.max() / 10) * 10)
    ax.plot([0, XM], [0, XM], color="#111111", lw=1.0, ls=(0, (4, 2)), zorder=1)
    ax.text(XM * 0.93, XM * 0.93 - 4.0, "equal", ha="right", va="top", fontsize=8, color="#111111")
    above = {}
    for g, mk in zip(GROUPS, ("o", "s", "^")):
        q = sp[sp.group == g].dropna(subset=["marker"])
        ax.scatter(q.marker, q.d3, s=16, color=GCOL[g], marker=mk, alpha=0.85, linewidths=0, zorder=3, label=g.capitalize())
        above[g] = (int((q.d3 > q.marker).sum()), len(q))
    ax.set_xlim(0, XM); ax.set_ylim(0, YM); ax.tick_params(labelsize=8)
    ax.set_xlabel("Surrogate AP displacement (mm)", fontsize=8.5); ax.set_ylabel("Lobe 3D displacement (mm)", fontsize=8.5)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, handletextpad=0.1, borderaxespad=0.0, labelspacing=0.2)
    letter(ax, "A", color="#111111")
    # C: share of lung positions displaced by no more than 5 mm, against the surrogate deviation (proportional motion)
    frames = []
    for f in sorted(glob.glob(str(res / "points" / "*_points_abs.csv"))):
        d_ = pd.read_csv(f, usecols=["lobe", "d3_mm", "x_mm", "y_mm", "z_mm"]); d_["case"] = Path(f).name.replace("_points_abs.csv", ""); frames.append(d_)
    PP = pd.concat(frames, ignore_index=True).merge(one[["case", "marker"]], on="case")
    PP = PP[PP.marker >= 3]; PP["ratio"] = PP.d3_mm / PP.marker
    PP["group"] = np.where(PP.lobe.str.contains("upper"), GROUPS[0], np.where(PP.lobe.str.contains("middle"), GROUPS[1], GROUPS[2]))
    # B: map of the ratio over the lung, in lung-normalised coordinates, averaged over patients
    for c_ in ("x_mm", "y_mm", "z_mm"):
        g_ = PP.groupby("case")[c_]; PP["n" + c_[0]] = (PP[c_] - g_.transform("min")) / (g_.transform("max") - g_.transform("min"))
    NB = 12; MAPN = matplotlib.colors.Normalize(0, 5)

    def lung_map(u, v):
        iu = np.clip((PP[u] * NB).astype(int), 0, NB - 1); iv = np.clip((PP[v] * NB).astype(int), 0, NB - 1)
        t = PP.assign(iu=iu, iv=iv).groupby(["case", "iu", "iv"]).ratio.median().reset_index()
        g_ = t.groupby(["iu", "iv"]).ratio.agg(["median", "size"]).reset_index(); g_ = g_[g_["size"] >= 6]
        M_ = np.full((NB, NB), np.nan); M_[g_.iv, g_.iu] = g_["median"]; return M_
    for k_, (u, lab_, w_) in enumerate((("nx", "Right                Left", 1.35), ("ny", "Anterior    Posterior", 1.0))):
        axm = fig.add_axes(box(2.72 + k_ * 1.45, y + 0.12, w_, h4 - 0.12))
        im_ = axm.imshow(lung_map(u, "nz"), origin="lower", cmap="plasma", norm=MAPN, extent=[0, 1, 0, 1], aspect="auto", interpolation="bilinear")
        axm.set_xticks([]); axm.set_yticks([]); axm.set_xlabel(lab_, fontsize=7.5)
        if k_ == 0: axm.set_ylabel("Caudal          Cranial", fontsize=7.5); letter(axm, "B")
        for sp_ in axm.spines.values(): sp_.set_visible(False)
    cax = fig.add_axes(box(2.72 + 1.45 + 1.0 + 0.06, y + 0.3, 0.08, h4 - 0.5)); cb = fig.colorbar(im_, cax=cax, extend="max"); cax.set_title("Ratio", fontsize=8, pad=3); cb.ax.tick_params(labelsize=7.5)
    ax = fig.add_axes(box(6.12, y, 1.33, h4)); RX = np.linspace(0, 8, 81); LES = {}
    PP["w"] = 1.0 / PP.groupby(["case", "group"]).ratio.transform("size")

    def wq(v, w, q):
        o = np.argsort(v); c = np.cumsum(w[o]) / w.sum(); return float(np.interp(q, c, v[o]))
    for g, ls_ in zip(GROUPS, ("-", "--", "-.")):
        q = PP[PP.group == g]
        per = np.array([[100 * np.mean(c_.ratio.values <= r_) for r_ in RX] for _, c_ in q.groupby("case")])
        ax.fill_between(RX, np.quantile(per, .25, axis=0), np.quantile(per, .75, axis=0), color=GCOL[g], alpha=0.13, linewidth=0)
        ax.plot(RX, per.mean(axis=0), color=GCOL[g], lw=1.5, ls=ls_, label=g.capitalize())
        LES[g] = dict(le1=100 * float((q.w * (q.ratio <= 1)).sum() / q.w.sum()), p50=wq(q.ratio.values, q.w.values, .5), p90=wq(q.ratio.values, q.w.values, .9))
    allq = dict(le1=100 * float((PP.w * (PP.ratio <= 1)).sum() / PP.w.sum()), p50=wq(PP.ratio.values, PP.w.values, .5), p90=wq(PP.ratio.values, PP.w.values, .9))
    ax.axvline(1, color="#111111", lw=0.8, ls=(0, (4, 2))); ax.text(1.12, 3, "equal", fontsize=8, rotation=90, va="bottom")
    ax.set_xlim(0, 8); ax.set_ylim(0, 100); ax.tick_params(labelsize=8)
    ax.set_xlabel("Ratio", fontsize=8.5); ax.set_ylabel("Locations at or below ratio (%)", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, borderaxespad=0.2, labelspacing=0.2)
    letter(ax, "C", color="#111111")
    print("lesson:", {k: {a_: round(b_, 1) for a_, b_ in v.items()} for k, v in LES.items()}, "all", {a_: round(b_, 1) for a_, b_ in allq.items()})
    sprd = PP.groupby(["case", "group"]).d3_mm.agg(lambda v: v.quantile(.9) - v.quantile(.1)).groupby("group").median()
    print("within-lobe p10-p90 spread of point displacement, median over patients (mm):", sprd.round(1).to_dict())
    print("point ratio p10/p50/p90:", {g: PP[PP.group == g].ratio.quantile([.1, .5, .9]).round(1).tolist() for g in GROUPS})
    u = sp[(sp.marker >= 3)]
    def win(w_):
        f = [u[u.group == g].d3 / u[u.group == g].marker for g in GROUPS]
        return (", ".join(f"{w_ * x.median():.0f}" for x in f[:2]) + f" and {w_ * f[2].median():.0f} mm",
                ", ".join(f"{w_ * x.quantile(.25):.0f} to {w_ * x.quantile(.75):.0f}" for x in f[:2]) + f" and {w_ * f[2].quantile(.25):.0f} to {w_ * f[2].quantile(.75):.0f} mm")
    ab = lambda g: f"{above[g][0]} of {above[g][1]}"
    L3 = lambda k, f="{:.0f}": ", ".join(f.format(LES[g][k]) for g in GROUPS[:2]) + " and " + f.format(LES[GROUPS[2]][k])
    CROPS["fig4"] = (1, y - 0.03, y + h4 + 0.52)
    text(fig, y + h4 + 0.56, "Figure 4. Lung displacement compared with surrogate displacement between end expiration and full inspiration. "
         "(A) Lobe three-dimensional displacement against AP displacement of the marker-block surrogate. Each patient contributes one "
         "symbol per lobe group. Symbols above the dashed line are lobes that moved further than the surrogate. This was the "
         f"case in {ab('upper lobes')} patients for the upper lobes, {ab('middle lobe')} for the middle lobe and {ab('lower lobes')} "
         "for the lower lobes. (B) Map of the ratio of lung displacement to surrogate displacement, in coronal and sagittal "
         "projection. Each patient's lung is scaled to a common box and the median over patients is shown at each location. "
         "(C) Cumulative distribution of the same ratio over 61,002 possible tumor locations (points on a 10 mm grid in the lungs), with each patient weighted "
         "equally. Lines are means over patients and bands are interquartile ranges. The dashed line marks equal displacement. "
         f"{allq['le1']:.0f}% of locations moved no further than the surrogate ({L3('le1')}% for the upper, middle and lower lobes). "
         f"Half of all locations moved no more than {allq['p50']:.1f} times the surrogate displacement and 90% no more than {allq['p90']:.1f} times. "
         f"If motion is proportional through the breath, a 3 mm surrogate deviation corresponds to {3 * allq['p50']:.0f} mm or less at half "
         f"of locations and {3 * allq['p90']:.0f} mm or less at 90%.")
    pdf.savefig(fig); plt.close(fig)
from pdf2image import convert_from_path
D = 200; pages = convert_from_path(out_pdf, dpi=D)
for name, (pg, ya, yb) in CROPS.items():
    pages[pg].crop((int((M - 0.02) * D), int((M + ya) * D), int((PW - M + 0.02) * D), int((M + yb) * D))).save(str(Path(out_pdf).parent / f"{name}.png"))
Path(out_pdf).with_suffix(".captions.txt").write_text("\n\n".join(CAPS))
print("wrote", out_pdf)
