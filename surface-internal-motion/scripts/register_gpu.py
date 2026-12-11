"""Registration and lung points for one pair, on the GPU.

1. coarse_gpu.py: lung-shape stage on the distance maps of the lung masks            -> <case>_dvf.npy
2. refine_convexadam.py, three passes (grid 4, search half-width 6, 4, 4)            -> <case>_dvf_ca3.npy
3. lung_positions.py with the final field: 10 mm grid points, overlap and vessel checks -> <case>_points.csv, <case>_summary.json

The GPU steps hold a file lock, so several batch workers can run side by side on one card.

Usage: python scripts/register_gpu.py scans_dir lungmask_dir seg_dir out_dir case
"""
import sys, os, time, subprocess, fcntl
from pathlib import Path
scans, lms, seg, out, c = sys.argv[1:6]; S = str(Path(__file__).resolve().parent); py = sys.executable; t0 = time.time()
if not os.path.exists(f"{out}/{c}_dvf_ca3.npy"):
    with open("/tmp/rider_gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); t0 = time.time()
        r = subprocess.run([py, f"{S}/coarse_gpu.py", scans, lms, out, c, "dvf"], capture_output=True, text=True)
        if r.returncode: sys.exit(f"{c} coarse stage failed: {r.stderr[-300:]}")
        for a, b, gs, hw in (("dvf", "dvf_ca", 4, 6), ("dvf_ca", "dvf_ca2", 4, 4), ("dvf_ca2", "dvf_ca3", 4, 4)):
            r = subprocess.run([py, f"{S}/refine_convexadam.py", scans, lms, out, c, a, b, str(gs), str(hw)], capture_output=True, text=True)
            if not os.path.exists(f"{out}/{c}_{b}.npy"): sys.exit(f"{c} refinement {b} failed: {r.stderr[-300:]}")
    for b in ("dvf_ca", "dvf_ca2"): os.remove(f"{out}/{c}_{b}.npy")
env = dict(os.environ, S2I_REG_S=str(round(time.time() - t0, 1)))
r = subprocess.run([py, f"{S}/lung_positions.py", scans, lms, seg, out, c, "dvf_ca3"], capture_output=True, text=True, env=env)
if r.returncode: sys.exit(f"{c} lung points failed: {r.stderr[-300:]}")
print(r.stdout.splitlines()[0][:400])
