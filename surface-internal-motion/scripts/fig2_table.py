"""Figure 2 (lobe AP and CC displacement against surrogate displacement, by dataset) and Table 1 (by dataset).
Usage: python scripts/fig2_table.py out_dir"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out = Path(sys.argv[1]); P = "surface-internal-motion"
COL = {"Learn2Reg": "#1F4E79", "DIR-Lab COPDgene": "#C0561F", "TCIA radiotherapy": "#2E7D5B"}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
A0 = pd.read_csv(f"{P}/results/all_cases.csv"); A0["excluded"] = A0.excluded.fillna(""); A = A0[A0.excluded == ""]
LOBES = ["upper", "middle", "lower"]
fig, axs = plt.subplots(2, 3, figsize=(7.5, 4.3), sharex=True, sharey=True); fig.subplots_adjust(left=0.09, right=0.99, bottom=0.11, top=0.90, wspace=0.08, hspace=0.12)
XM = float(np.ceil(np.nanmax(A[["marker", "surface"]].values) / 5) * 5); R = {}
for i, (comp, cn) in enumerate((("ap", "AP"), ("cc", "CC"))):
    for j, k in enumerate(LOBES):
        ax = axs[i, j]; ax.axhline(0, color="#C9C9C9", lw=0.6)
        for ds, c in COL.items():
            q = A[A.dataset == ds]
            ax.scatter(q.marker, q[f"{comp}_{k}"], s=12, color=c, linewidths=0, alpha=0.9)
            ax.scatter(q.surface, q[f"{comp}_{k}"], s=12, marker="s", facecolors="none", edgecolors=c, linewidths=0.8)
        m = A.dropna(subset=["marker"]); s_ = A.dropna(subset=["surface"])
        R[(comp, k)] = (np.corrcoef(m.marker, m[f"{comp}_{k}"])[0, 1], np.corrcoef(s_.surface, s_[f"{comp}_{k}"])[0, 1])
        ax.text(0.03, 0.96, "ABCDEF"[i * 3 + j], transform=ax.transAxes, fontsize=12, weight="bold", va="top"); ax.tick_params(labelsize=8)
        if i == 0: ax.set_title(f"{k.capitalize()} lobe{'s' if k != 'middle' else ''}", fontsize=9)
        if i == 1: ax.set_xlabel("Surrogate AP displacement (mm)", fontsize=8.5)
        if j == 0: ax.set_ylabel(f"Lobe {cn} displacement (mm)", fontsize=8.5)
axs[0, 0].set_xlim(0, XM)
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=c, label=f"{d} (n = {int((A.dataset == d).sum())})") for d, c in COL.items()] +
           [Line2D([], [], marker="o", ls="", ms=4, color="#5C5C5C", label="marker block"), Line2D([], [], marker="s", ls="", ms=4, mfc="none", color="#5C5C5C", label="surface region")],
           loc="upper center", ncol=5, fontsize=7.5, frameon=False, handletextpad=0.1, columnspacing=1.0, bbox_to_anchor=(0.54, 1.005))
fig.savefig(out / "fig2.png", dpi=200)
rr = lambda comp, n: ", ".join(f"{R[(comp, k)][n]:.2f}" for k in LOBES)
print("CAPTION r: AP marker", rr("ap", 0), "| AP surface", rr("ap", 1), "| CC marker", rr("cc", 0), "| CC surface", rr("cc", 1), "| n", len(A))
mi = lambda s, d=0: f"{s.median():.{d}f} ({s.quantile(.25):.{d}f} to {s.quantile(.75):.{d}f})"
rows = [("Pairs analyzed", lambda q, ds: f"{len(q)}"),
        ("Lung volume, inspiration / expiration, median (range)", lambda q, ds: f"{q.volume_ratio.median():.2f} ({q.volume_ratio.min():.2f} to {q.volume_ratio.max():.2f})"),
        ("Marker-block surrogate AP displacement, mm", lambda q, ds: mi(q.marker.dropna(), 1)), ("Surface-region surrogate AP displacement, mm", lambda q, ds: mi(q.surface.dropna(), 1))]
for k in LOBES: rows.append((f"{k.capitalize()} lobe{'s' if k != 'middle' else ''}: CC / AP / 3D displacement, mm", lambda q, ds, k=k: f"{mi(q[f'cc_{k}'])} / {mi(q[f'ap_{k}'])} / {mi(q[f'd3_{k}'])}"))
print("| Item | " + " | ".join(COL) + " |"); print("|---|" + "---|" * len(COL))
for name, f in rows: print(f"| {name} | " + " | ".join(f(A[A.dataset == ds], ds) for ds in COL) + " |")
print("excluded:", A0[A0.excluded != ""][["case", "excluded"]].values.tolist(), "| processed", A0.groupby("dataset").size().to_dict())
