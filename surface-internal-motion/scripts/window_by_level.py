"""Largest surrogate window for a 5 mm tumor margin as a function of where on the midline the surrogate sits
(craniocaudal level relative to the lower end of the sternum). Usage: python scripts/window_by_level.py out_dir"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = Path(sys.argv[1]); P = "surface-internal-motion"; MARGIN = 5.0
COL = {"Learn2Reg": "#1F4E79", "DIR-Lab COPDgene": "#C0561F", "TCIA radiotherapy": "#2E7D5B"}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
A = pd.read_csv(f"{P}/results/all_cases.csv").set_index("case"); PR = pd.read_csv(out / "skin_profile_by_level.csv", index_col=0); PR.columns = PR.columns.astype(float)
LEV = PR.columns.values; A = A.loc[PR.index]; res = []
fig, axs = plt.subplots(1, 3, figsize=(7.5, 3.4), sharey=True); fig.subplots_adjust(left=0.09, right=0.99, bottom=0.22, top=0.92, wspace=0.12)
for lv in LEV:
    m = PR[lv]; ok = m >= 3
    for sel, name in ((A.dataset == A.dataset, "All"),) + tuple((A.dataset == d, d) for d in COL):
        q = ok & sel & m.notna(); n_meas = int((m.notna() & sel).sum())
        rec = dict(level=lv, dataset=name, n_measured=n_meas, n_usable=int(q.sum()), skin_median=float(m[sel].median()) if n_meas else np.nan)
        for k in ("upper", "lower"):
            rec[f"ratio_{k}"] = float((A.loc[q, f"d3_{k}"] / m[q]).median()) if q.sum() >= 5 else np.nan
        mm = m.notna() & sel
        rec["r_cc_lower"] = float(np.corrcoef(m[mm], A.loc[mm, "cc_lower"])[0, 1]) if mm.sum() >= 8 else np.nan
        res.append(rec)
R = pd.DataFrame(res); R["window_upper"] = MARGIN / R.ratio_upper; R["window_lower"] = MARGIN / R.ratio_lower; R.to_csv(out / "window_by_level.csv", index=False)
for ax, col_, ttl in ((axs[0], "window_upper", "Upper-lobe tumor"), (axs[1], "window_lower", "Lower-lobe tumor")):
    for name, c in list(COL.items()) + [("All", "#111111")]:
        q = R[R.dataset == name]; ax.plot(q[col_], q.level, color=c, lw=2.2 if name == "All" else 1.3, label=name, alpha=1 if name == "All" else 0.85)
    ax.axhline(0, color="#111111", lw=0.8, ls=(0, (4, 2))); ax.axhspan(-90, -40, color="#FFD54A", alpha=0.18, linewidth=0); ax.set_xlim(0, 6)
    ax.set_xlabel(f"Largest breathing surrogate window (mm)\nthat keeps tumor displacement within {MARGIN:.0f} mm", fontsize=8); ax.set_title(ttl, fontsize=9); ax.tick_params(labelsize=8)
axs[0].set_ylabel("Surrogate level above lower end of sternum (mm)", fontsize=8.5); axs[0].legend(fontsize=7, frameon=False, loc="upper left")
axs[0].text(5.9, 4, "lower end of sternum", fontsize=7, ha="right", va="bottom")
q = R[R.dataset == "All"]; axs[2].plot(q.r_cc_lower, q.level, color="#111111", lw=2.2); axs[2].axvline(0, color="#C9C9C9", lw=0.8); axs[2].axhline(0, color="#111111", lw=0.8, ls=(0, (4, 2))); axs[2].axhspan(-90, -40, color="#FFD54A", alpha=0.18, linewidth=0)
axs[2].set_xlim(-0.5, 1); axs[2].set_xlabel("Correlation of skin movement with\ncraniocaudal lower-lobe displacement", fontsize=8.5); axs[2].set_title("Between patients", fontsize=9); axs[2].tick_params(labelsize=8)
for ax, l in zip(axs, "ABC"): ax.text(0.03, 0.03, l, transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")
axs[0].set_ylim(-130, 170); fig.savefig(out / "window_by_level.png", dpi=200)
pd.set_option("display.width", 200)
print(R[R.dataset == "All"][["level", "n_measured", "n_usable", "skin_median", "ratio_upper", "ratio_lower", "window_upper", "window_lower", "r_cc_lower"]].iloc[::2].round(2).to_string(index=False))
print(R[(R.dataset != "All") & R.level.isin([-70, -50, 0, 50, 100])][["level", "dataset", "n_measured", "n_usable", "window_upper", "window_lower"]].round(1).to_string(index=False))
