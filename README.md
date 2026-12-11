# dibh-itv

External-to-internal motion correspondence for breath-hold lung SBRT: how far a lung tumor can move while an external breathing surrogate (marker block or surface region) stays within its window. Three public datasets of paired inspiration/expiration breath-hold CT are analyzed separately. A fourth dataset of repeat breath-hold scans with tumor contours (RIDER Lung CT) is being added.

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

## Setup (Linux or WSL)

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Install the CUDA build of PyTorch that matches the GPU driver before `requirements.txt` if the default wheel does not see the GPU. TotalSegmentator downloads its model weights on first use.

## On a GPU machine

- `refine_convexadam.py` uses CUDA when available. On a GPU the search can be widened (`grid_sp` 3, `disp_hw` 6) and the Adam grid refined (`grid_sp_adam` 1); the CPU settings were limited by memory.
- In the batch scripts, remove `--fast --device cpu -nr 1 -ns 1` from the TotalSegmentator call.
- elastix runs on CPU.

## RIDER Lung CT (repeat breath-hold, real tumors)

TCIA RIDER Lung CT: 32 lung cancer patients, two breath-hold chest CT scans within 15 minutes, with the patient leaving the table between them, and tumor contours for both scans. It tests the small-deviation case: surrogate difference between two breath-holds against tumor displacement.

- Copy `surface-internal-motion/rider_series.json` to `data/rider/selected.json`.
- `surface-internal-motion/batch_rider.py [budget_seconds]` downloads each pair from the TCIA API, aligns the second scan to the first on bone (cross-correlation start, translation, then six degrees of freedom), crops, segments, registers and refines. It is idempotent; rerun until all pairs are done. 31 of 32 patients have both scans.
- Then: `scripts/rigid_ref.py data/rider_ds data/rider_lm $R/points $R/rigid_ref.csv`, `scripts/abs_points.py $R/points`, `scripts/surrogate_table.py data/rider_ds $R seg_rider`, `scripts/rider_tumor.py $R/tumor.csv`, `scripts/rider_analysis.py $R/rider_cases.csv`, with `R=surface-internal-motion/results/rider`.
- The first scan is stored as `exp` and the second as `insp` only to match the file names the pipeline expects.

## Status at the last commit

- Inspiration/expiration datasets: all 60 pairs registered and refined (Learn2Reg 30, DIR-Lab COPDgene 10, TCIA 20). TCIA pairs 02 and 03 are excluded (the dataset notes very little motion between inhale and exhale), leaving 58.
- Landmark error on DIR-Lab COPDgene, 3,000 landmarks: median 1.8 mm, mean 4.0 mm (median landmark displacement 22 mm); 72% within 3 mm, 82% within 5 mm.
- `results/final/numbers.json`, Figures 2 and 3 and `abstract.txt` (299 words) are built from the 58 pairs.
- `scripts/landmark_ratio.py` repeats the lobe displacement and ratio from the expert landmarks alone.
- Learn2Reg case 009 shows cranial lower-lobe displacement with a lung volume ratio of 2.2 and needs review.
- RIDER: pipeline written and tested on the first patients; processing and analysis are not finished, and no RIDER results are in the repository yet.

## Not in the repository

CT images, deformation fields, segmentations, per-landmark files and figures that show DIR-Lab images.
