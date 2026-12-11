"""TCIA RIDER Lung CT: two breath-hold chest CT scans of 32 lung cancer patients, taken within 15 minutes with the
patient leaving the table between them. Downloads each pair, resamples to 1.5 x 1.5 x 2 mm, crops to a common body box,
segments, registers and samples lung points. The first scan is stored as "exp" (fixed) and the second as "insp"
(moving) only to match the file names the pipeline expects; both are breath-holds at a similar level. Idempotent.

Usage: python batch_rider.py [budget_seconds] [download_only]
"""
import subprocess, os, sys, time, json, zipfile, shutil
import numpy as np, SimpleITK as sitk
from scipy import ndimage as ndi
P = "surface-internal-motion"; OUT = f"{P}/results/rider/points"; API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
sel = json.load(open("data/rider/selected.json")); budget = float(sys.argv[1]) if len(sys.argv) > 1 else 540; t0 = time.time(); only_dl = len(sys.argv) > 2
for d in ("data/rider_ds", "data/rider_lm", "seg_rider", OUT, "data/rider/dicom"): os.makedirs(d, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
ids = {p: f"rider_{i + 1:02d}" for i, p in enumerate(sorted(sel))}; json.dump(ids, open("data/rider/ids.json", "w"), indent=0)
for p in sorted(sel):
    c = ids[p]; cts = sorted(sel[p].get("ct", []), key=lambda x: x["SeriesNumber"] or 0)
    if len(cts) != 2 or os.path.exists(f"{OUT}/{c}_dvf_ca3.npy"): continue
    if time.time() - t0 > budget - 300: break
    try:
        for ph, x in zip(("exp", "insp"), cts):
            ds = f"data/rider_ds/{c}_{ph}.nii.gz"
            if os.path.exists(ds): continue
            dd = f"data/rider/dicom/{c}_{ph}"; os.makedirs(dd, exist_ok=True)
            for attempt in range(4):
                subprocess.run(["curl", "-sS", "--max-time", "400", "-o", dd + ".zip", f"{API}/getImage?SeriesInstanceUID={x['SeriesInstanceUID']}"])
                try: zipfile.ZipFile(dd + ".zip").extractall(dd); break
                except Exception as e: log(c, ph, "download retry", repr(e)[:60]); time.sleep(15)
            os.remove(dd + ".zip")
            r = sitk.ImageSeriesReader(); r.SetFileNames(r.GetGDCMSeriesFileNames(dd)); im = r.Execute(); sp = (1.5, 1.5, 2.0)
            json.dump({"series": x["SeriesInstanceUID"], "size": im.GetSize(), "spacing": im.GetSpacing(), "origin": im.GetOrigin()}, open(f"data/rider_ds/{c}_{ph}.json", "w"))
            size = [int(round(n * s / t)) for n, s, t in zip(im.GetSize(), im.GetSpacing(), sp)]
            sitk.WriteImage(sitk.Resample(im, size, sitk.Transform(), sitk.sitkLinear, im.GetOrigin(), sp, im.GetDirection(), -1024, sitk.sitkInt16), ds); shutil.rmtree(dd)
        if only_dl: log(c, "downloaded"); continue
        if not os.path.exists(f"data/rider_ds/{c}.cropped"):
            # put the second scan on the grid of the first (scanner coordinates kept), then crop both to one body box
            a, b = (sitk.ReadImage(f"data/rider_ds/{c}_{ph}.nii.gz") for ph in ("exp", "insp"))
            z0 = max(a.GetOrigin()[2], b.GetOrigin()[2]); z1 = min(a.GetOrigin()[2] + 2.0 * a.GetSize()[2], b.GetOrigin()[2] + 2.0 * b.GetSize()[2])
            lo = [min(a.GetOrigin()[k], b.GetOrigin()[k]) for k in (0, 1)]; hi = [max(a.GetOrigin()[k] + 1.5 * a.GetSize()[k], b.GetOrigin()[k] + 1.5 * b.GetSize()[k]) for k in (0, 1)]
            size = [int((hi[0] - lo[0]) / 1.5), int((hi[1] - lo[1]) / 1.5), int((z1 - z0) / 2.0)]; ims = {}
            for ph, im in (("exp", a), ("insp", b)): ims[ph] = sitk.Resample(im, size, sitk.Transform(), sitk.sitkLinear, (lo[0], lo[1], z0), (1.5, 1.5, 2.0), a.GetDirection(), -1024, sitk.sitkInt16)
            # six-degree-of-freedom rigid alignment of the second scan to the first on bone (the patient left the table between scans)
            import itk, tempfile
            tmp = tempfile.mkdtemp(); cl = lambda im: sitk.Clamp(sitk.Cast(im, sitk.sitkFloat32), sitk.sitkFloat32, -1000, 400); tf = {}
            def bone(im):
                m = sitk.GetImageFromArray(ndi.binary_dilation(sitk.GetArrayFromImage(im) > 150, iterations=2).astype(np.uint8)); m.CopyInformation(im); return m
            cur = ims["insp"]
            def coarse(f_im, m_im):   # translation t with m(x + t) ~ f(x), from the cross-correlation of the bone masks at quarter resolution
                F, M = (ndi.zoom((sitk.GetArrayFromImage(i_) > 150).astype(np.float32), 0.25, order=1) for i_ in (f_im, m_im))
                C = np.fft.irfftn(np.conj(np.fft.rfftn(F)) * np.fft.rfftn(M), F.shape); k = np.array(np.unravel_index(np.argmax(C), C.shape)); k = np.where(k > np.array(F.shape) / 2, k - np.array(F.shape), k)
                return [float(k[2] * 6.0), float(k[1] * 6.0), float(k[0] * 8.0)]
            c0 = coarse(ims["exp"], cur); tf["init"] = c0; cur = sitk.Resample(cur, ims["exp"], sitk.TranslationTransform(3, c0), sitk.sitkLinear, -1024, sitk.sitkInt16)
            for kind in ("translation", "rigid"):
                for nm, im in (("f", cl(ims["exp"])), ("m", cl(cur)), ("fm", bone(ims["exp"])), ("mm", bone(cur))): sitk.WriteImage(im, f"{tmp}/{nm}.nii.gz")
                po = itk.ParameterObject.New(); pm = po.GetDefaultParameterMap(kind, 3); pm["MaximumNumberOfIterations"] = ["300"]; pm["ErodeMask"] = ["false"]; pm["AutomaticTransformInitialization"] = ["false"]; pm["RequiredRatioOfValidSamples"] = ["0.05"]; po.AddParameterMap(pm)
                el = itk.ElastixRegistrationMethod.New(itk.imread(f"{tmp}/f.nii.gz", itk.F), itk.imread(f"{tmp}/m.nii.gz", itk.F)); el.SetParameterObject(po); el.SetLogToConsole(False); el.SetNumberOfThreads(1)
                el.SetFixedMask(itk.imread(f"{tmp}/fm.nii.gz", itk.UC)); el.UpdateLargestPossibleRegion()
                mp = el.GetTransformParameterObject().GetParameterMap(0); par = [float(v) for v in mp["TransformParameters"]]
                if kind == "translation": T = sitk.TranslationTransform(3, par); tf["translation"] = par
                else:
                    cen = [float(v) for v in mp["CenterOfRotationPoint"]]; T = sitk.Euler3DTransform(); T.SetComputeZYX(False); T.SetCenter(cen); T.SetRotation(*par[:3]); T.SetTranslation(par[3:]); tf["euler"] = par; tf["center"] = cen
                cur = sitk.Resample(cur, ims["exp"], T, sitk.sitkLinear, -1024, sitk.sitkInt16)
            ims["insp"] = cur; json.dump(tf, open(f"data/rider_ds/{c}_prealign.json", "w")); shutil.rmtree(tmp, ignore_errors=True)
            l3, h3 = None, None
            for im in ims.values():
                m = ndi.binary_opening(sitk.GetArrayFromImage(im) > -400, iterations=2); lab, k = ndi.label(m); m = lab == (1 + np.argmax(ndi.sum(m, lab, range(1, k + 1))))
                w = np.nonzero(m); l_, h_ = [int(v.min()) for v in w], [int(v.max()) for v in w]
                l3 = l_ if l3 is None else [min(u, v) for u, v in zip(l3, l_)]; h3 = h_ if h3 is None else [max(u, v) for u, v in zip(h3, h_)]
            for ph, im in ims.items():
                n = im.GetSize(); x0, x1 = max(0, l3[2] - 6), min(n[0], h3[2] + 7); y0, y1 = max(0, l3[1] - 10), min(n[1], h3[1] + 7)
                sitk.WriteImage(im[x0:x1, y0:y1, :], f"data/rider_ds/{c}_{ph}.nii.gz")
            open(f"data/rider_ds/{c}.cropped", "w").write("1")
        for ph in ("insp", "exp"):
            ds = f"data/rider_ds/{c}_{ph}.nii.gz"; sg = f"seg_rider/{c}_{ph}"
            if not (os.path.isdir(sg) and len(os.listdir(sg)) > 100):
                subprocess.run(["timeout", "500", "TotalSegmentator", "-i", ds, "-o", sg, "--fast", "--device", "cpu", "-nr", "1", "-ns", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            m = None
            for l in LOBES:
                a = sitk.ReadImage(f"{sg}/{l}.nii.gz"); m = a if m is None else sitk.Or(m, a)
            sitk.WriteImage(m, f"data/rider_lm/{c}_{ph}.nii.gz")
        if not (os.path.exists(f"{OUT}/{c}_summary.json") and os.path.exists(f"{OUT}/{c}_dvf.npy")):
            r = subprocess.run([sys.executable, f"{P}/scripts/lung_positions.py", "data/rider_ds", "data/rider_lm", "seg_rider", OUT, c], capture_output=True, text=True)
            log(c, "exit", r.returncode, (r.stdout.splitlines() or [r.stderr[-300:]])[0][:230])
        for a_, b_, gs, hw in (("dvf", "dvf_ca", 4, 6), ("dvf_ca", "dvf_ca2", 4, 4), ("dvf_ca2", "dvf_ca3", 4, 4)):
            if os.path.exists(f"{OUT}/{c}_{b_}.npy") or os.path.exists(f"{OUT}/{c}_dvf_ca3.npy"): continue
            subprocess.run(["timeout", "400", sys.executable, f"{P}/scripts/refine_convexadam.py", "data/rider_ds", "data/rider_lm", OUT, c, a_, b_, str(gs), str(hw)], capture_output=True, text=True)
            if not os.path.exists(f"{OUT}/{c}_{b_}.npy") and hw == 6:   # out of memory on large lungs: narrower search
                subprocess.run(["timeout", "400", sys.executable, f"{P}/scripts/refine_convexadam.py", "data/rider_ds", "data/rider_lm", OUT, c, a_, b_, "4", "4"], capture_output=True, text=True); log(c, "first refinement pass rerun with search half-width 4")
        for b_ in ("dvf_ca", "dvf_ca2"):
            if os.path.exists(f"{OUT}/{c}_{b_}.npy") and os.path.exists(f"{OUT}/{c}_dvf_ca3.npy"): os.remove(f"{OUT}/{c}_{b_}.npy")
        log(c, "refined", os.path.exists(f"{OUT}/{c}_dvf_ca3.npy"))
    except Exception as e:
        log(c, "failed", repr(e)[:200])
        if "ImageFileReader" in repr(e) or "zip" in repr(e).lower():   # unreadable file from an interrupted run: download again next time
            import glob
            for f in glob.glob(f"data/rider_ds/{c}*") + glob.glob(f"data/rider_lm/{c}_*"): os.remove(f)
            for ph in ("exp", "insp"): shutil.rmtree(f"seg_rider/{c}_{ph}", ignore_errors=True)
log("stop")
