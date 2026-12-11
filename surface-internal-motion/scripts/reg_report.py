"""Case-by-case registration report: one image per case (overlays for each registration stage, landmark error where
expert landmarks exist) and an index.html with a summary table.

Usage: python scripts/reg_report.py out_dir [only_missing]
"""
import sys, os, json, glob, html
from pathlib import Path
import numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
out = Path(sys.argv[1]); (out / "img").mkdir(parents=True, exist_ok=True); only_missing = len(sys.argv) > 2
P = "surface-internal-motion"
C = [("DIR-Lab COPDgene (breath-hold, expert landmarks)", "data/copd_ds", "data/copd_lm", f"{P}/results/dirlab_copd/points", [f"copd_{i:02d}" for i in range(1, 11)]),
     ("TCIA ventilation (breath-hold, radiotherapy patients)", "data/vent_ds", "data/vent_lm", f"{P}/results/ventilation/points", [f"vent_{i:02d}" for i in range(1, 21)]),
     ("Learn2Reg (breath-hold)", "data/l2r_ds", "data/l2r/selectedCases_nii/lungMasks", f"{P}/results/learn2reg/points", [f"case_{i:03d}" if i != 10 else "case_0010" for i in range(1, 31)])]
SP = [0.625, 0.645, 0.652, 0.590, 0.647, 0.633, 0.625, 0.586, 0.664, 0.742]
STAGES = [("none", "No registration"), ("dvf", "lung-shape stage"), ("dvf_ca3", "lung-shape stage + refinement")]
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9})


def landmarks(c):
    i = int(c.split("_")[1]); sp = (SP[i - 1], SP[i - 1], 2.5); src = f"data/dirlab_copd/copd{i}/copd{i}/copd{i}"
    nz = os.path.getsize(src + "_eBHCT.img") // (512 * 512 * 2)
    lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{src}_300_{tag}_xyz_r1.txt")[:, :3])
    return lm("iBH"), lm("eBH")


rows = []
for cohort, sc, lmd, pd_, cases in C:
    for c in cases:
        if not os.path.exists(f"{pd_}/{c}_summary.json"): continue
        S = json.load(open(f"{pd_}/{c}_summary.json")); st = [s for s in STAGES if s[0] == "none" or os.path.exists(f"{pd_}/{c}_{s[0]}.npy")]
        rec = dict(cohort=cohort, case=c, stages=[s[1] for s in st], final=st[-1][1], vessel_before=S.get("vessel_dist_before_mm"), vessel_after=S.get("vessel_dist_after_mm"),
                   dice_after=float(np.mean([v for k, v in S.items() if k.startswith("dice_after")])), tre={})
        ex = sitk.ReadImage(f"{sc}/{c}_exp.nii.gz", sitk.sitkFloat32); ih = sitk.ReadImage(f"{sc}/{c}_insp.nii.gz", sitk.sitkFloat32)
        sx, sy, sz = ex.GetSpacing(); ox, oy, oz = ex.GetOrigin(); isx, isy, isz = ih.GetSpacing(); iox, ioy, ioz = ih.GetOrigin()
        E, I = sitk.GetArrayFromImage(ex), sitk.GetArrayFromImage(ih)
        L = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f"{lmd}/{c}_exp.nii.gz", sitk.sitkUInt8), ex, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
        w = np.nonzero(L); jc = int(w[1].mean()); xr = w[2][w[2] < w[2].mean()]; ic = int(xr.mean())
        fields = {k: (None if k == "none" else np.load(f"{pd_}/{c}_{k}.npy").astype(np.float32)) for k, _ in st}
        lm = landmarks(c) if c.startswith("copd") else None
        if lm:
            pi, pe = lm; idx = np.stack([pe[:, 2] / sz, pe[:, 1] / sy, pe[:, 0] / sx])
            for k, name in st:
                d = 0 if fields[k] is None else np.stack([ndi.map_coordinates(fields[k][..., q], idx, order=1, mode="nearest") for q in range(3)], 1)
                rec["tre"][name] = np.linalg.norm(pe + d - pi, axis=1)
        rows.append(rec)
        if only_missing and os.path.exists(out / "img" / f"{c}.jpg") and json.load(open(out / "img" / f"{c}.json")).get("final") == rec["final"]: continue
        n = len(st); ncol = n + (1 if lm else 0)
        fig, axs = plt.subplots(2, ncol, figsize=(3.3 * ncol, 6.2), squeeze=False)
        win = lambda a: np.clip((a + 1000) / 900, 0, 1)

        def warped_slice(f, plane):
            if plane == "cor": zz, xx = np.mgrid[0:E.shape[0], 0:E.shape[2]].astype(np.float32); yy = np.full_like(zz, jc); dd = 0 if f is None else f[:, jc, :, :]
            else: zz, yy = np.mgrid[0:E.shape[0], 0:E.shape[1]].astype(np.float32); xx = np.full_like(zz, ic); dd = 0 if f is None else f[:, :, ic, :]
            d0, d1, d2 = (0, 0, 0) if f is None else (dd[..., 0], dd[..., 1], dd[..., 2])
            return ndi.map_coordinates(I, np.stack([(oz + zz * sz + d2 - ioz) / isz, (oy + yy * sy + d1 - ioy) / isy, (ox + xx * sx + d0 - iox) / isx]), order=1, mode="constant", cval=-1000)
        for a, (k, name) in enumerate(st):
            for r_, plane in enumerate(("cor", "sag")):
                fx = E[:, jc, :] if plane == "cor" else E[:, :, ic]; mv = warped_slice(fields[k], plane)
                rgb = np.stack([win(fx), win(mv), win(mv)], -1)[::-1]
                asp = sz / (sx if plane == "cor" else sy)
                axs[r_, a].imshow(rgb, aspect=asp, interpolation="bilinear"); axs[r_, a].axis("off")
                if r_ == 0:
                    t = name + (f"\nlandmark error {rec['tre'][name].mean():.1f} mm mean, {np.median(rec['tre'][name]):.1f} median" if lm else "")
                    axs[r_, a].set_title(t, fontsize=9)
        if lm:
            ax = axs[0, n]
            for name, col in zip([s[1] for s in st], ("#9A9A9A", "#C0561F", "#1F4E79")):
                v = np.sort(rec["tre"][name]); ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=col, lw=1.4, label=name)
            ax.set_xlim(0, 40); ax.set_ylim(0, 100); ax.set_xlabel("Landmark error (mm)"); ax.set_ylabel("Landmarks at or below (%)"); ax.legend(fontsize=7.5, frameon=False, loc="lower right")
            ax.spines[["top", "right"]].set_visible(False)
            ax = axs[1, n]; fin = rec["tre"][st[-1][1]]
            ax.imshow(win(E[:, jc, :])[::-1], cmap="gray", aspect=sz / sx, extent=[0, E.shape[2] * sx, 0, E.shape[0] * sz], alpha=0.5)
            scp = ax.scatter(pe[:, 0], pe[:, 2], c=fin, s=7, cmap="plasma", vmin=0, vmax=15); ax.axis("off"); ax.set_title(f"Landmarks, error after {st[-1][1]} (mm)", fontsize=8.5)
            fig.colorbar(scp, ax=ax, fraction=0.04, pad=0.02, extend="max")
        fig.tight_layout(pad=0.4); fig.savefig("/tmp/rr.png", dpi=105); plt.close(fig)
        Image.open("/tmp/rr.png").convert("RGB").save(out / "img" / f"{c}.jpg", quality=82)
        json.dump(dict(final=rec["final"]), open(out / "img" / f"{c}.json", "w")); print(c, flush=True)

# ---- index.html
f1 = lambda v: "" if v is None else f"{v:.1f}"
H = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
     '<title>Registration results by case</title>',
     '<meta name="claude:search" content="Case-by-case registration results for paired breath-hold lung CT. A summary table lists landmark error, vessel distance and lobe overlap for each patient, and each patient has overlay images of the expiration scan and the mapped inspiration scan for every registration stage. Plain white report page with one table and one image per case.">',
     '<style>:root{--paper:#fff;--ink:#111;--text:#1F1F1F;--muted:#5C5C5C;--accent:#0B5FD1;--rule:#E3E3E3;--danger:#B3261E}',
     '@media (prefers-color-scheme:dark){:root{--paper:#121212;--ink:#F2F2F2;--text:#E6E6E6;--muted:#A8A8A8;--accent:#7FB3FF;--rule:#303030;--danger:#FF8A7A}}',
     'body{background:var(--paper);color:var(--text);font:17px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;margin:0;padding:20px}',
     'main{max-width:1280px;margin:0 auto}h1{font-size:30px;line-height:1.2;color:var(--ink);margin:0 0 8px}h2{font-size:22px;color:var(--ink);margin:40px 0 10px}h3{font-size:18px;color:var(--ink);margin:28px 0 6px}',
     'p{max-width:760px}a{color:var(--accent)}table{border-collapse:collapse;font-size:14px;width:100%}th{font-size:13px;font-weight:600;color:var(--muted);text-align:left;border-bottom:1px solid var(--ink);padding:5px 8px}',
     'td{border-bottom:1px solid var(--rule);padding:5px 8px}.wrap{overflow-x:auto}.bad{color:var(--danger);font-weight:600}img{max-width:100%;height:auto;border:1px solid var(--rule);border-radius:3px}.meta{font-size:14px;color:var(--muted)}',
     '@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}</style></head><body><main>',
     '<h1>Registration results by case</h1>',
     '<p>Expiration scan in red, inspiration scan mapped onto it in cyan. Grey means the two agree. Top row coronal, bottom row sagittal through the right lung. Landmark error is the distance between the mapped expiration landmark and the expert inspiration landmark (300 per case, DIR-Lab COPDgene only). Vessel distance and lobe overlap are from the final field.</p>']
for cohort, *_ in C:
    rs = [r for r in rows if r["cohort"] == cohort]
    if not rs: continue
    lmk = any(r["tre"] for r in rs)
    H.append(f"<h2>{html.escape(cohort)}</h2><div class='wrap'><table><tr><th>Case</th><th>Stage shown last</th>" + ("<th>Landmark displacement (mm)</th><th>Error, lung-shape stage: mean / median</th><th>Error, final: mean / median / 95th</th><th>Final, over 10 mm</th>" if lmk else "") + "<th>Vessel distance before / after (mm)</th><th>Lobe overlap after (Dice)</th></tr>")
    for r in rs:
        t = ""
        if lmk:
            u = r["tre"].get("No registration"); e = r["tre"].get("lung-shape stage"); f = r["tre"][r["final"]]; bad = (f > 10).mean() > 0.1
            t = f"<td>{u.mean():.1f}</td><td>{e.mean():.1f} / {np.median(e):.1f}</td><td class='{'bad' if bad else ''}'>{f.mean():.1f} / {np.median(f):.1f} / {np.quantile(f, .95):.1f}</td><td class='{'bad' if bad else ''}'>{100 * (f > 10).mean():.0f}%</td>"
        H.append(f"<tr><td><a href='#{r['case'].replace('_', '-')}'>{r['case']}</a></td><td>{r['final']}</td>{t}<td>{f1(r['vessel_before'])} / {f1(r['vessel_after'])}</td><td>{r['dice_after']:.2f}</td></tr>")
    if lmk and any(r["final"] != "No registration" for r in rs):
        ref = [r for r in rs if r["final"] == "lung-shape stage + refinement"]
        if ref:
            a = np.concatenate([r["tre"][r["final"]] for r in ref]); e = np.concatenate([r["tre"]["lung-shape stage"] for r in ref])
            H.append(f"</table></div><p class='meta'>Refined cases pooled ({len(ref)} cases, {len(a)} landmarks): lung-shape stage {e.mean():.1f} mm mean, {np.median(e):.1f} median; final {a.mean():.1f} mm mean (SD {a.std():.1f}), {np.median(a):.1f} median, 95th percentile {np.quantile(a, .95):.1f} mm.</p>")
        else: H.append("</table></div>")
    else: H.append("</table></div>")
    for r in rs:
        H.append(f"<h3 id='{r['case'].replace('_', '-')}'>{r['case']}</h3><p class='meta'>Stages: {', '.join(r['stages'])}.</p><img loading='lazy' src='img/{r['case']}.jpg' alt='Registration overlays for {r['case']}'>")
H.append("</main></body></html>")
(out / "index.html").write_text("\n".join(H)); print("index written;", len(rows), "cases")
