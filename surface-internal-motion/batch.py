"""Learn2Reg lung CT (Zenodo 4279348): 30 inspiration/expiration pairs. Downloads each pair and its lung masks, resamples to
1.5 x 1.5 x 2 mm, segments on the GPU, registers on the GPU (scripts/register_gpu.py) and samples lung points. Idempotent.

Usage: python batch.py
"""
import subprocess, os, sys, time, gc
from remotezip import RemoteZip
import SimpleITK as sitk
URL="https://zenodo.org/api/records/4279348/files/learn2reg_lungData_OriginalSize.zip/content"
P="surface-internal-motion"; OUT=f"{P}/results/learn2reg/points"
cases=[f"case_{i:03d}" for i in range(1,31)]; cases[9]="case_0010"
PART=[int(v) for v in os.environ.get("S2I_PART","0/1").split("/")]; GPU=["flock","/tmp/rider_gpu.lock"]   # S2I_PART=k/n: this copy takes every n-th case; GPU steps take a lock
LM="data/l2r/selectedCases_nii/lungMasks"
for d_ in ("data/l2r_ds", "seg", OUT): os.makedirs(d_, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"),*a,flush=True)
for k_,c in enumerate(cases):
    if os.path.exists(f"{OUT}/{c}_summary.json") or k_%PART[1]!=PART[0]: continue
    try:
        for ph in ("exp","insp"):
            ds=f"data/l2r_ds/{c}_{ph}.nii.gz"
            if not os.path.exists(f"{LM}/{c}_{ph}.nii.gz"):
                with RemoteZip(URL) as z: z.extract(f"selectedCases_nii/lungMasks/{c}_{ph}.nii.gz","data/l2r")
            if not os.path.exists(ds):
                src=f"selectedCases_nii/scans/{c}_{ph}.nii.gz"
                for attempt in range(10):
                    try:
                        with RemoteZip(URL) as z: z.extract(src,"data/l2r")
                        break
                    except Exception as e:
                        log(c,ph,"download retry",repr(e)[:60]); time.sleep(30)
                        if os.path.exists(f"data/l2r/{src}"): os.remove(f"data/l2r/{src}")
                im=sitk.ReadImage(f"data/l2r/{src}", sitk.sitkInt16); sp=(1.5,1.5,2.0)
                size=[int(round(n*s/t)) for n,s,t in zip(im.GetSize(),im.GetSpacing(),sp)]
                o=sitk.Resample(im,size,sitk.Transform(),sitk.sitkLinear,im.GetOrigin(),sp,im.GetDirection(),-2048,sitk.sitkInt16)
                sitk.WriteImage(o,ds); del im,o; gc.collect(); os.remove(f"data/l2r/{src}")
            if not (os.path.isdir(f"seg/{c}_{ph}") and len(os.listdir(f"seg/{c}_{ph}"))>100):
                subprocess.run(GPU+["timeout","400","TotalSegmentator","-i",ds,"-o",f"seg/{c}_{ph}","--fast","--device","gpu"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        r=subprocess.run([sys.executable,f"{P}/scripts/register_gpu.py","data/l2r_ds",LM,"seg",OUT,c],capture_output=True,text=True)
        log(c,"exit",r.returncode,(r.stdout.splitlines() or [str(r.stderr)[-200:]])[0][:230])
    except Exception as e:
        log(c,"FAILED",repr(e)[:200])
log("ALL DONE")
