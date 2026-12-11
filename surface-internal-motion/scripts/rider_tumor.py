"""RIDER Lung CT: tumor centroid in each of the two scans from the TEST / RETEST RTSTRUCT contours on TCIA.
Writes one row per patient with the centroid in scanner coordinates (LPS, mm) in each scan and the series each belongs to.

Usage: python scripts/rider_tumor.py out.csv
"""
import sys, os, json, zipfile, subprocess, glob, shutil
import numpy as np, pandas as pd, pydicom
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
sel = json.load(open("data/rider/selected.json")); ids = json.load(open("data/rider/ids.json")); rows = []
for p in sorted(sel):
    c = ids[p]; ct = {json.load(open(f)).get("series"): ph for ph in ("exp", "insp") for f in [f"data/rider_ds/{c}_{ph}.json"] if os.path.exists(f)}
    row = {"case": c}
    for x in sel[p].get("rt", []):
        dd = f"data/rider/rt/{c}_{x['SeriesDescription']}"
        if not glob.glob(dd + "/*.dcm"):
            os.makedirs(dd, exist_ok=True)
            subprocess.run(["curl", "-sS", "--max-time", "120", "-o", dd + ".zip", f"{API}/getImage?SeriesInstanceUID={x['SeriesInstanceUID']}"])
            try: zipfile.ZipFile(dd + ".zip").extractall(dd); os.remove(dd + ".zip")
            except Exception as e: print(c, "rtstruct download failed", repr(e)[:60]); continue
        ds = pydicom.dcmread(glob.glob(dd + "/*.dcm")[0])
        try: ref = ds.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID
        except Exception: ref = None
        ph = ct.get(ref); names = [r.ROIName for r in ds.StructureSetROISequence]
        pts = [np.array(cs.ContourData, float).reshape(-1, 3) for rc in ds.ROIContourSequence for cs in getattr(rc, "ContourSequence", [])]
        if ph is None or not pts: print(c, x["SeriesDescription"], "no match", ref is not None, len(pts)); continue
        # centroid: mean of slice centroids weighted by slice polygon area
        ar = np.array([0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))) for q in pts]); cen = np.array([q.mean(0) for q in pts])
        g = (cen * ar[:, None]).sum(0) / ar.sum(); zs = sorted({round(q[0, 2], 2) for q in pts}); dz = np.median(np.diff(zs)) if len(zs) > 1 else 1.25
        row.update({f"x_{ph}": g[0], f"y_{ph}": g[1], f"z_{ph}": g[2], f"vol_ml_{ph}": ar.sum() * dz / 1000, f"label_{ph}": x["SeriesDescription"], f"roi_{ph}": ";".join(names)})
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(sys.argv[1], index=False); print(T.round(1).to_string())
