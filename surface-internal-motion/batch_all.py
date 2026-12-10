"""Work queue over the three cohorts. Each call does up to `budget_s` seconds of work, one case at a time, and is idempotent.
Order: DIR-Lab COPD (pipeline, refinement, landmark error), TCIA ventilation (pipeline, refinement), Learn2Reg (refinement).

Usage: python batch_all.py [budget_s]
"""
import subprocess, sys, os, time, glob
P = "surface-internal-motion"; budget = float(sys.argv[1]) if len(sys.argv) > 1 else 520; t0 = time.time()
C = {"copd": ("data/copd_ds", "data/copd_lm", f"{P}/results/dirlab_copd/points", [f"copd_{i:02d}" for i in range(1, 11)]),
     "vent": ("data/vent_ds", "data/vent_lm", f"{P}/results/ventilation/points", [f"vent_{i:02d}" for i in range(1, 21)]),
     "l2r": ("data/l2r_ds", "data/l2r/selectedCases_nii/lungMasks", f"{P}/results/learn2reg/points", [f"case_{i:03d}" if i != 10 else "case_0010" for i in range(1, 31)])}
def left(need): return budget - (time.time() - t0) > need
def run(cmd, tmo): return subprocess.run(["timeout", str(tmo)] + cmd, capture_output=True, text=True)
def refine(co, c):
    sc, lm, pd_, _ = C[co]
    for a, b, gs, hw in (("dvf", "dvf_ca", 4, 6), ("dvf_ca", "dvf_ca2", 4, 4), ("dvf_ca2", "dvf_ca3", 4, 4)):
        if os.path.exists(f"{pd_}/{c}_{b}.npy"): continue
        if not left(110): return False
        r = run([sys.executable, f"{P}/scripts/refine_convexadam.py", sc, lm, pd_, c, a, b, str(gs), str(hw)], 400)
        if not os.path.exists(f"{pd_}/{c}_{b}.npy"): print(c, "refine failed", r.stderr[-200:], flush=True); return False
    for b in ("dvf_ca", "dvf_ca2"):
        if os.path.exists(f"{pd_}/{c}_{b}.npy") and os.path.exists(f"{pd_}/{c}_dvf_ca3.npy"): os.remove(f"{pd_}/{c}_{b}.npy")
    return True
stop = False
for co, script in (("copd", "batch_copd.py"), ("vent", "batch_vent.py"), ("l2r", None)):
    sc, lm, pd_, cases = C[co]
    for c in cases:
        if os.path.exists(f"{pd_}/{c}_dvf_ca3.npy"): continue
        if not os.path.exists(f"{pd_}/{c}_summary.json"):
            if script is None or not left(330): stop = True; break
            subprocess.run(["timeout", "560", sys.executable, f"{P}/{script}", "1"], capture_output=True, text=True)
            if not os.path.exists(f"{pd_}/{c}_summary.json"): print(c, "pipeline did not finish", flush=True); stop = True; break
        if not refine(co, c): stop = True; break
        print(time.strftime("%H:%M:%S"), c, "done", flush=True)
    if stop: break
n = {co: len(glob.glob(f"{C[co][2]}/*_dvf_ca3.npy")) for co in C}; print("refined so far", n, flush=True)
