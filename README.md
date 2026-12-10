# dibh-itv

External-to-internal motion correspondence for breath-hold lung SBRT: how large a surrogate window (marker block or surface region) can be before the tumor moves outside its margin. Three public datasets of paired inspiration/expiration breath-hold CT are analyzed separately.

## Layout

Run everything from the repository root. Image data are not in the repository; scripts expect these folders beside `surface-internal-motion/`:

| Folder | Content |
|---|---|
| `data/l2r_ds`, `data/l2r/selectedCases_nii/lungMasks` | Learn2Reg lung CT (Zenodo 4279348), resampled to 1.5 x 1.5 x 2 mm, and its lung masks |
| `data/tcia/vent_series.json`, `data/vent_ds`, `data/vent_lm` | TCIA CT-vs-PET-Ventilation-Imaging series list, resampled breath-hold pairs, lung masks |
| `data/dirlab_copd/copdN/copdN/`, `data/copd_ds`, `data/copd_lm` | DIR-Lab COPDgene packs as unzipped (requires their usage agreement), resampled pairs, lung masks |
| `seg`, `seg_vent`, `seg_copd` | TotalSegmentator output per scan |

## Getting the data

- Learn2Reg: `batch.py` downloads each pair from Zenodo.
- TCIA: copy `surface-internal-motion/tcia_vent_series.json` to `data/tcia/vent_series.json`; `batch_vent.py` downloads each pair from the TCIA API.
- DIR-Lab COPDgene: download the ten packs with your own access and unzip each to `data/dirlab_copd/copdN/`.

## Pipeline

| Step | Script |
|---|---|
| Download, resample, segment, first registration (elastix, two stages), 10 mm grid points | `surface-internal-motion/batch.py` (Learn2Reg), `batch_vent.py` (TCIA), `batch_copd.py` (DIR-Lab COPD, also landmark error) |
| Registration refinement (ConvexAdam, three passes) | `scripts/refine_convexadam.py`; `batch_all.py` runs the whole queue |
| Landmark error on DIR-Lab COPD | `scripts/copd_tre.py dvf_ca3` |
| Rigid lung and bone alignment | `scripts/rigid_ref.py` |
| Surrogate displacement (sternum-based marker-block patch and surface region) | `scripts/abs_points.py`, then `scripts/surrogate_table.py scans results seg` |
| Combined tables | `scripts/final_points.py` -> `results/all_cases.csv`, `results/all_locations.csv.gz` |
| Figures and numbers | `scripts/fig_final.py surface-internal-motion/results/final` -> `fig1.png`, `fig4.png`, `numbers.json` |
| Case-by-case registration report | `scripts/reg_report.py report` |

## On a GPU machine

- `refine_convexadam.py` uses CUDA when available. On a GPU the search can be widened (`grid_sp` 3, `disp_hw` 6) and the Adam grid refined (`grid_sp_adam` 1); the CPU settings were limited by memory.
- In the batch scripts, remove `--fast --device cpu -nr 1 -ns 1` from the TotalSegmentator call.
- elastix runs on CPU.

## Status at the last commit

- DIR-Lab COPDgene: 10 of 10 pairs refined. Landmark error over 3,000 landmarks: mean 4.0 mm, median 1.8 mm (median landmark displacement 22 mm). Cases 2, 5 and 10 have 15 to 30% of landmarks off by more than 10 mm.
- TCIA: 12 of 20 pairs refined. Pairs 02 and 03 are excluded (the dataset notes very little motion between inhale and exhale).
- Learn2Reg: 30 pairs with the first registration only; refinement not yet run.
- `results/final/numbers.json` and the bracketed values in `abstract.txt` are provisional until all pairs are refined.

## Not in the repository

CT images, deformation fields, segmentations, per-landmark files and figures that show DIR-Lab images.
