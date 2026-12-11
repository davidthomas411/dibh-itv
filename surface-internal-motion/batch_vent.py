"""TCIA CT-vs-PET-Ventilation-Imaging: breath-hold inspiration/expiration pairs of 20 lung radiotherapy patients.
Downloads each pair, resamples to 1.5 x 1.5 x 2 mm, segments, registers and samples lung points. Idempotent.

Usage: python batch_vent.py [max_new_cases]
"""
import subprocess, os, sys, time, json, zipfile, shutil
import SimpleITK as sitk
P = "surface-internal-motion"; OUT = f"{P}/results/ventilation/points"; API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
series = json.load(open("data/tcia/vent_series.json")); limit = int(sys.argv[1]) if len(sys.argv) > 1 else 99; done = 0
PART = [int(v) for v in os.environ.get("S2I_PART", "0/1").split("/")]; GPU = ["flock", "/tmp/rider_gpu.lock"]   # S2I_PART=k/n: this copy takes every n-th case; GPU steps take a lock
for d_ in ("data/vent_ds", "data/vent_lm", "seg_vent", OUT, "data/tcia/dicom"): os.makedirs(d_, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
for k_, p in enumerate(sorted({x["PatientID"] for x in series})):
    c = p.replace("CT-PET-VI-", "vent_")
    if os.path.exists(f"{OUT}/{c}_summary.json") or k_ % PART[1] != PART[0]: continue
    if done >= limit: break
    done += 1
    try:
        for x in series:
            d = x.get("SeriesDescription") or ""
            if x["PatientID"] != p or x["Modality"] != "CT" or not ("Thorax Insp" in d or "Thorax Exp" in d): continue
            ph = "insp" if "Insp" in d else "exp"; ds = f"data/vent_ds/{c}_{ph}.nii.gz"
            if not os.path.exists(ds):
                dd = f"data/tcia/dicom/{c}_{ph}"; os.makedirs(dd, exist_ok=True)
                for attempt in range(5):
                    subprocess.run(["curl", "-sS", "--max-time", "400", "-o", dd + ".zip", f"{API}/getImage?SeriesInstanceUID={x['SeriesInstanceUID']}"])
                    try: zipfile.ZipFile(dd + ".zip").extractall(dd); break
                    except Exception as e: log(c, ph, "download retry", repr(e)[:60]); time.sleep(20)
                os.remove(dd + ".zip")
                r = sitk.ImageSeriesReader(); r.SetFileNames(r.GetGDCMSeriesFileNames(dd)); im = r.Execute(); sp = (1.5, 1.5, 2.0)
                size = [int(round(n * s / t)) for n, s, t in zip(im.GetSize(), im.GetSpacing(), sp)]
                o = sitk.Resample(im, size, sitk.Transform(), sitk.sitkLinear, im.GetOrigin(), sp, im.GetDirection(), -1024, sitk.sitkInt16)
                sitk.WriteImage(o, ds); shutil.rmtree(dd)
        # crop both scans to one common box around the body (removes air and couch; the scanner frame is kept)
        if not os.path.exists(f"data/vent_ds/{c}.cropped"):
            import numpy as np
            from scipy import ndimage as ndi
            ims = {ph: sitk.ReadImage(f"data/vent_ds/{c}_{ph}.nii.gz") for ph in ("insp", "exp")}
            lo, hi = None, None
            for im in ims.values():
                a_ = sitk.GetArrayFromImage(im) > -400; a_ = ndi.binary_opening(a_, iterations=2)
                lab, k = ndi.label(a_); a_ = lab == (1 + np.argmax(ndi.sum(a_, lab, range(1, k + 1))))
                w = np.nonzero(a_); l_, h_ = [int(v.min()) for v in w], [int(v.max()) for v in w]
                lo = l_ if lo is None else [min(u, v) for u, v in zip(lo, l_)]; hi = h_ if hi is None else [max(u, v) for u, v in zip(hi, h_)]
            for ph, im in ims.items():
                n = im.GetSize()                                   # (x, y, z); arrays are (z, y, x)
                x0, x1 = max(0, lo[2] - 6), min(n[0], hi[2] + 7); y0, y1 = max(0, lo[1] - 10), min(n[1], hi[1] + 7)
                sitk.WriteImage(im[x0:x1, y0:y1, :], f"data/vent_ds/{c}_{ph}.nii.gz")
            open(f"data/vent_ds/{c}.cropped", "w").write("1")
            for ph in ("insp", "exp"): shutil.rmtree(f"seg_vent/{c}_{ph}", ignore_errors=True)
        for ph in ("insp", "exp"):
            ds = f"data/vent_ds/{c}_{ph}.nii.gz"
            sg = f"seg_vent/{c}_{ph}"
            if not (os.path.isdir(sg) and len(os.listdir(sg)) > 100):
                subprocess.run(GPU + ["timeout", "500", "TotalSegmentator", "-i", ds, "-o", sg, "--fast", "--device", "gpu"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            m = None
            for l in LOBES:
                a = sitk.ReadImage(f"{sg}/{l}.nii.gz"); m = a if m is None else sitk.Or(m, a)
            sitk.WriteImage(m, f"data/vent_lm/{c}_{ph}.nii.gz")
        r = subprocess.run([sys.executable, f"{P}/scripts/register_gpu.py", "data/vent_ds", "data/vent_lm", "seg_vent", OUT, c], capture_output=True, text=True)
        log(c, "exit", r.returncode, (r.stdout.splitlines() or [str(r.stderr)[-300:]])[0][:230])
    except Exception as e:
        log(c, "FAILED", repr(e)[:200])
log("batch end")
