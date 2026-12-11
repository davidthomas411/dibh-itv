"""Registration-free check: lobe displacement from the DIR-Lab COPDgene expert landmarks (no deformable registration),
after the same rigid lung-and-bone alignment, compared with the registration-based lobe displacement and ratio.
Usage: python scripts/landmark_ratio.py out.csv"""
import sys, os, numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi
P = "surface-internal-motion"; SP = [0.625, 0.645, 0.652, 0.590, 0.647, 0.633, 0.625, 0.586, 0.664, 0.742]
A = pd.read_csv(f"{P}/results/all_cases.csv").set_index("case"); R = pd.read_csv(f"{P}/results/dirlab_copd/rigid_ref.csv").set_index("case"); rows = []
G = {"upper": ["lung_upper_lobe_left", "lung_upper_lobe_right"], "middle": ["lung_middle_lobe_right"], "lower": ["lung_lower_lobe_left", "lung_lower_lobe_right"]}
for i in range(1, 11):
    c = f"copd_{i:02d}"; sp = (SP[i - 1], SP[i - 1], 2.5); src = f"data/dirlab_copd/copd{i}/copd{i}/copd{i}"
    nz = os.path.getsize(src + "_eBHCT.img") // (512 * 512 * 2)
    lm = lambda tag: (lambda q: np.stack([(q[:, 0] - 1) * sp[0], (q[:, 1] - 1) * sp[1], (nz - q[:, 2]) * sp[2]], 1))(np.loadtxt(f"{src}_300_{tag}_xyz_r1.txt")[:, :3])
    pi, pe = lm("iBH"), lm("eBH"); d = pi - pe - R.loc[c, ["tx", "ty", "tz"]].values.astype(float)
    idx = np.stack([pe[:, 2] / 2.0, pe[:, 1] / 1.5, pe[:, 0] / 1.5]); row = {"case": c, "marker": A.loc[c, "marker"]}
    for g, names in G.items():
        m = np.zeros(len(pe), bool)
        for n in names:
            a = np.asanyarray(nib.load(f"seg_copd/{c}_exp/{n}.nii.gz").dataobj).transpose(2, 1, 0)
            m |= ndi.map_coordinates(a.astype(np.float32), idx, order=0, mode="nearest") > 0.5
        row[f"n_{g}"] = int(m.sum())
        if m.sum() >= 5:
            row[f"lm_cc_{g}"] = float(np.mean(-d[m, 2])); row[f"lm_d3_{g}"] = float(np.mean(np.linalg.norm(d[m], axis=1)))
        row[f"reg_cc_{g}"] = A.loc[c, f"cc_{g}"]; row[f"reg_d3_{g}"] = A.loc[c, f"d3_{g}"]
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 250); print(T.round(1).to_string())
U = T[T.marker >= 3]
for g in G:
    a, b = U[f"lm_d3_{g}"] / U.marker, U[f"reg_d3_{g}"] / U.marker; k = a.notna() & b.notna()
    print(g, "n", int(k.sum()), "ratio landmarks median", round(a[k].median(), 2), "range", round(a[k].min(), 2), round(a[k].max(), 2), "| registration median", round(b[k].median(), 2), "range", round(b[k].min(), 2), round(b[k].max(), 2), "| r between the two", round(np.corrcoef(a[k], b[k])[0, 1], 2), "| mean abs diff d3 mm", round((U[f'lm_d3_{g}'] - U[f'reg_d3_{g}'])[k].abs().mean(), 1), "| r(marker, lm_cc)", round(np.corrcoef(U.marker[k], U[f'lm_cc_{g}'][k])[0, 1], 2))
