# Notes for Claude Code

Read `README.md` first: it has the layout, data sources, pipeline order and status.

## What the study is

AAPM annual-meeting abstract (deadline January 26, 2027) with supporting data, to be expanded into a clinical paper. Question: how far can a lung tumor move while an external breathing surrogate (marker block or surface region) stays within its window during breath-hold SBRT. `abstract.txt` is the current abstract (300-word limit). The abstract, figures and captions live in a Claude Doc that the author edits; do not rewrite the abstract without being asked.

## Conventions in the code

- All volumes are resampled to 1.5 x 1.5 x 2 mm. Arrays are (z, y, x); deformation fields are `(z, y, x, [dx, dy, dz])` in mm and map the first scan (`exp`, fixed) to the second (`insp`, moving).
- Stored displacement signs: `cc = -dz` (positive caudal), `ap = -dy` (positive anterior), `lr = dx`.
- The rigid lung-and-bone translation in `rigid_ref.csv` is subtracted from lung displacement (`d - t`) and added to the surrogate (`marker + ty`).
- Surrogates are measured on the skin over the sternum found by TotalSegmentator: marker block = 30 mm wide patch within 15 mm of the caudal end of the sternum; surface region = anterior skin within 100 mm of the midline along the sternum.
- The ratio is lobe three-dimensional displacement divided by surrogate AP displacement, for patients with at least 3 mm of surrogate displacement.
- Registration is `scripts/register_gpu.py` (lung-shape stage, then three ConvexAdam passes); the final field is `<case>_dvf_ca3.npy`. One GPU job at a time; the batch scripts take the lock `/tmp/rider_gpu.lock`.
- Run scripts from the repository root, one heavy job at a time on a small machine.

## Rules from the author

- US spelling. Plain statements of fact; no clever phrases. Documents must read standalone.
- Figures: real data only, standard journal layout (panel letters, captions in the document and not in the image), specific axis labels, matched axis limits, raw data shown before summaries, no exclusions without a stated reason.
- Say "surrogate", "marker block" and "surface region". Say "possible tumor locations" for the 10 mm grid points.
- Do not redistribute DIR-Lab images, per-landmark files (`*_tre.csv`) or figures that show DIR-Lab CT. `.gitignore` keeps them out.
- TCIA ventilation pairs 02 and 03 are excluded for the reason given in the README; nothing else is excluded.

## Open work

1. RIDER Lung CT: all 31 pairs are processed and the five analysis steps are run (`results/rider/`). Still to do: review rider_05 and rider_15 (spine shift over 3 mm after alignment), rider_08 and rider_13 (field and contour tumor displacement differ by more than 5 mm), and write the comparison against the inspiration/expiration ratios (1.40 upper lobes, 2.56 lower lobes with the GPU registration). Only 2 of 31 pairs have a marker-block difference of 3 mm or more.
2. `abstract.txt` was updated on December 11, 2026 with the GPU registration numbers and one RIDER result. The Claude Doc may still hold the earlier text; the author decides what goes there.
3. Review Learn2Reg case 009 (suspected registration failure).
4. Rebuild the registration report (`scripts/reg_report.py report`) and the supporting document after any rerun. `supplement.py`, `supporting_doc.py`, `render3d.py` and `landmark_check.py` read `<case>_dvf.npy`, which is now the lung-shape stage and not an elastix field.
5. Larger cohorts need applications (COPDGene, SPIROMICS) or registration (EMPIRE10); these are not started.

## Known limits to keep stated

- One breath-hold pair per patient in the three inspiration/expiration datasets; the tumor displacement for a 3 to 5 mm window is scaled from the full inspiration-to-expiration difference.
- No tumors in those datasets; lung tissue stands in for tumor. RIDER is the only dataset with tumor contours.
- Registration is validated against landmarks in DIR-Lab COPDgene only.
